//! Player-visible inputs shared by the referee and search actors.

pub mod batching;
pub mod belief;
pub mod klv;
pub mod lanes;
pub mod leaves;
pub mod movegen;
pub mod packet;
pub mod pipeline_data;
pub mod preranker;
pub mod referee;
pub mod sampling;
#[cfg(feature = "search-profile")]
pub mod search_profile;
pub(crate) mod tuned;

// Keep the ordinary engine free of TLS accesses and hot-path clock reads.
#[cfg(not(feature = "search-profile"))]
#[macro_export]
macro_rules! profile_scope {
    ($($tokens:tt)*) => {};
}

#[macro_export]
macro_rules! profiled {
    ($phase:ident, $body:expr) => {{
        $crate::profile_scope!($phase);
        $body
    }};
}

/// Physical tile counts for A through Z followed by blanks.
pub type Rack = [u8; 27];

pub enum Seat {
    First,
    Second,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Player<H> {
    pub rack: Rack,
    pub private_history: H,
}

/// P contains only public data, H the observations retained by one player.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct World<P, H> {
    pub public: P,
    pub players: [Player<H>; 2],
    pub bag: Vec<u8>,
}

pub struct Observation<'a, P, H> {
    pub public: &'a P,
    pub own: &'a Player<H>,
    pub unseen: Rack,
    pub opponent_rack_size: usize,
    pub bag_size: usize,
}

impl<P, H> World<P, H> {
    pub fn observation(&self, seat: Seat) -> Observation<'_, P, H> {
        let i = seat as usize;
        let opponent = &self.players[1 - i];
        let mut unseen = opponent.rack;
        for &tile in &self.bag {
            unseen[usize::from(tile)] += 1;
        }
        Observation {
            public: &self.public,
            own: &self.players[i],
            unseen,
            opponent_rack_size: opponent.rack.iter().map(|&n| usize::from(n)).sum(),
            bag_size: self.bag.len(),
        }
    }
}
pub mod player;
pub mod warm;
