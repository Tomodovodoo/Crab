// One block per (candidate, head). A warp projects one square at a time.
// Heads 0/1 see the mover's kept tiles, heads 2/3 the public unseen pool.
// Even/odd heads read the two respective cross-check directions.
__constant__ int response_points[26] = {1,3,3,2,1,4,2,4,1,8,5,1,3,1,1,3,10,1,1,1,1,4,4,8,4,10};
__device__ float response_bonus(unsigned word, int ch) {
    int multiplier = (1 + ((word >> 9) & 3)) * (1 + ((word >> 11) & 3));
    return response_points[ch] * (multiplier - 1) * 0.1f;
}
// Multiplier of a privately supplied tile count at this square. All the
// board work in this factor can be shared across possible refills.
__device__ float response_slope(int ch, int head, const unsigned* cell, int placed, int after) {
    unsigned word=cell[0], mask=cell[1+(head&1)] & 0x07fffffeu;
    if (placed>=0 || (word&127) || !(ch==26 ? mask : (mask & (2u<<ch)))) return 0.f;
    float weight=1.f;
    if (after) {
        int base=(word>>(13+8*(head&1)))&255;
        weight=((word>>29)&1) ? 1.f+base*(1+((word>>11)&3))*0.1f : 0.25f;
    }
    return weight*(ch==26 ? 1.f : 1.f+response_bonus(word,ch));
}
__device__ float response_feature(int ch, int head, const unsigned* cell,
                                  const float* q, int placed, int after) {
    if (ch<27) {
        if (placed<0) return response_slope(ch,head,cell,placed,after)*q[(head<2?0:27)+ch];
        if (ch==26) return (placed & 32)!=0;
        return (placed & 31)==ch ? 1.f + ((placed & 32) ? 0.f : response_bonus(cell[0],ch)) : 0.f;
    }
    if (ch == 27) return placed >= 0;
    if (ch == 28) return q[54]; // score margin after this move
    if (ch == 29) return q[55]; // remaining bag
    if (ch == 30) return q[56]; // static leave
    return q[57 + (head >= 2)]; // public unit bias or private rack anagram count
}

__device__ const unsigned* response_cells(const unsigned* cells,int board,int row,
        const unsigned short* slots,int after,const int* ends,const unsigned* patches,
        int* tile,unsigned* updated) {
    if (threadIdx.x < 225) tile[threadIdx.x] = -1;
    __syncthreads();
    if (threadIdx.x < 7) {
        unsigned slot = slots[row * 7 + threadIdx.x];
        if (slot) tile[(slot >> 6) - 1] = slot & 63;
    }
    __syncthreads();
    if (after) {
        for (int i=threadIdx.x; i<225*3; i+=256) updated[i]=cells[board*225*3+i];
        __syncthreads();
        for (int j=ends[row]+threadIdx.x; j<ends[row+1]; j+=256) {
            const unsigned* p=patches+4*j;
            unsigned* cell=updated+3*p[0];
            cell[0]=(cell[0] & (15u<<9)) | p[1]; // Square premiums do not move.
            cell[1]=p[2];
            cell[2]=p[3];
        }
        __syncthreads();
    }
    return after ? updated : cells+board*225*3;
}

K response_pool(const float* z, const unsigned* cells, const int* boards,
                const unsigned short* slots, const float* queries, int after, const int* ends,
                const unsigned* patches, float* heads,
                const float* upstream, float* dz) {
    int row = blockIdx.x / 4, head = blockIdx.x % 4, board = boards[row];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    __shared__ float keys[225], values[225], weights[225], mean;
    __shared__ int tile[225];
    __shared__ unsigned updated[225*3];
    const unsigned* board_cells=response_cells(cells,board,row,slots,after,ends,patches,tile,updated);
    for (int sq = warp; sq < 225; sq += 8) {
        int pos = board * 225 + sq;
        const unsigned* cell = board_cells + sq * 3;
        float feature = response_feature(lane, head, cell, queries + row * 59, tile[sq], after);
        int i = (pos * 4 + head) * 64 + lane;
        float k = sum32(feature * z[i]), v = sum32(feature * z[i + 32]);
        // A placement head can attend to its few placed tiles among 225 locations.
        if (lane == 0) {
            keys[sq] = k + (head < 2 && tile[sq] >= 0 ? 4.f : 0.f);
            values[sq] = v;
        }
    }
    __syncthreads();
    if (warp == 0) {
        float mx = -1e30f;
        for (int s = lane; s < 225; s += 32) mx = fmaxf(mx, keys[s]);
        mx = max32(mx);
        float den = 0.f, total = 0.f;
        for (int s = lane; s < 225; s += 32) {
            float a = expf(keys[s] - mx);
            weights[s] = a;
            den += a;
            total += a * values[s];
        }
        den = sum32(den);
        total = sum32(total) / den;
        for (int s = lane; s < 225; s += 32) weights[s] /= den;
        if (lane == 0) {
            mean = total;
            heads[blockIdx.x] = total;
        }
    }
    if (!dz) return;
    __syncthreads();
    for (int sq = warp; sq < 225; sq += 8) {
        int pos = board * 225 + sq, i = (pos * 4 + head) * 64 + lane;
        float f = response_feature(lane, head, board_cells + sq * 3, queries + row * 59, tile[sq], after);
        if (f != 0.f) {
            float dv = f * weights[sq] * upstream[row];
            atomicAdd(dz+i, dv * (values[sq]-mean));
            atomicAdd(dz+i+32, dv);
        }
    }
}

// Minimize the mean squared error of within-field differences. Targets are
// (teacher MP minus static anchor) in units of five percentage points.
K response_loss(int fields, float scale, const int* offsets, const float* heads,
                const float* targets, float* upstream) {
    int i = I;
    if (i >= fields) return;
    int start = offsets[i], end = offsets[i+1];
    float mean = 0.f;
    for (int j=start; j<end; ++j) {
        float error = -targets[j];
        for (int h=0; h<4; ++h) error += heads[4*j+h];
        upstream[j] = error;
        mean += error;
    }
    mean /= end-start;
    for (int j=start; j<end; ++j)
        upstream[j] = (upstream[j]-mean) * (scale / fields / (end-start));
}

// For one board and a batch of distinct moves, materialize fixed coefficients
// of the same key and value dot products evaluated by response_pool. The two
// 225-square vectors are padded to 256 for the strided Tensor Core product.
K response_coefficients(const float* z, const unsigned* cells, const unsigned short* slots,
                        const float* context, const int* ends, const unsigned* patches, att* coefficients) {
    int arm=blockIdx.x/4, h=blockIdx.x%4, lane=threadIdx.x%32, warp=threadIdx.x/32;
    __shared__ int tile[225];
    __shared__ unsigned updated[225*3];
    const unsigned* board=response_cells(cells,0,arm,slots,1,ends,patches,tile,updated);
    for (int s=warp; s<256; s+=8) {
        float k=0.f,v=0.f,constant_k=0.f,constant_v=0.f;
        if (s<225) {
            const float* w=z+(s*4+h)*64;
            const unsigned* cell=board+3*s;
            if (lane<27) {
                float slope=response_slope(lane,h,cell,tile[s],1);
                k=slope*w[lane];
                v=slope*w[32+lane];
            } else if (lane==31) {
                k=w[lane];
                v=w[32+lane];
            }
            float fixed=(lane<27 && tile[s]<0) || lane==31 ? 0.f
                : response_feature(lane,h,cell,context+59*arm,tile[s],1);
            constant_k=sum32(fixed*w[lane]) + (h<2 && tile[s]>=0 ? 4.f : 0.f);
            constant_v=sum32(fixed*w[32+lane]);
        }
        int i=(blockIdx.x*32+lane)*512+s;
        st(coefficients,i,lane==27 ? constant_k : k);
        st(coefficients,i+256,lane==27 ? constant_v : v);
    }
}
K response_vectors(int arms,int worlds,const unsigned char* racks,const float* bias,att* vectors) {
    int i=I;
    if (i>=arms*4*worlds*32) return;
    int ch=i%32, world=i/32%worlds, h=i/(32*worlds)%4, arm=i/(128*worlds);
    int pair=world*arms+arm, side=h>=2;
    float x=ch<27 ? 0.5f*racks[(pair*2+side)*27+ch] : (ch==27 ? 1.f : (ch==31 ? bias[pair*2+side] : 0.f));
    st(vectors,i,x);
}
K response_matrix_pool(int arms,int worlds,const att* products,float* output) {
    int pair=blockIdx.x,world=pair/arms,arm=pair%arms,h=threadIdx.x/32,lane=threadIdx.x%32;
    const att* kv=products+((arm*4+h)*worlds+world)*512;
    float mx=-1e30f;
    for(int s=lane;s<225;s+=32) mx=fmaxf(mx,ld(kv,s));
    mx=max32(mx);
    float den=0.f, num=0.f;
    for(int s=lane;s<225;s+=32) {
        float weight=expf(ld(kv,s)-mx);
        den+=weight;
        num+=weight*ld(kv,256+s);
    }
    float m=sum32(num)/sum32(den);
    __shared__ float means[4];
    if(lane==0) means[h]=m;
    __syncthreads();
    if(threadIdx.x==0) output[pair]=0.5f+0.05f*(means[0]+means[1]+means[2]+means[3]);
}
