// Decode only the two pre-refill leaves and their combined unseen inventory.
K axial_physical_gather(const unsigned* packed, int field, unsigned* cells,
                        float* ctx, float* physical, float* target) {
    int b=blockIdx.x, i=threadIdx.x;
    const unsigned* board=packed+1738ull*(64ull*field+b/2)+3+868*(b%2);
    const float* c=(const float*)(board+675);
    for(int j=i;j<675;j+=blockDim.x) cells[b*675+j]=board[j];
    for(int j=i;j<192;j+=blockDim.x) physical[b*192+j]=c[j];
    if(i==0) target[b]=__uint_as_float(board[-1]);
    if(i>=128) return;
    float v=0;
    if(i<27) v=c[i];
    else if(i<54) v=c[54+i-27];
    else if(i<81) {
        int t=i-54;
        // All terms are exact multiples of 1/8. Reassigning unseen tiles
        // among the two refills and bag leaves this multiset unchanged.
        v=c[155+t]+.5f*(c[96+t]+c[128+t]-c[t]-c[54+t]);
    } else if(i<91) v=c[i];
    else if(i<93) v=c[182+i-91];
    else if(i==93) v=c[186];
    else if(i>=94 && i<97) v=c[188+i-94];
    ctx[128*b+i]=v;
}

K axial_head_compact(int n,const float* raw,float* head){
    int i=I;if(i<n) head[i]=raw[48*(i/8)+i%8];
}
K axial_head_grad(int n,const float* head,unsigned short* dy){
    int i=I;if(i<n)dy[i]=to_half(i%48<8?16.f*head[8*(i/48)+i%48]:0.f);
}


// A freshly opened residual head sends very small derivatives into the
// trunk. Undo the extra FP16 loss scale after all transposed GEMMs.
K axial_unscale(int n,float* grad){
    int i=I;if(i<n)grad[i]*=.0625f;
}
