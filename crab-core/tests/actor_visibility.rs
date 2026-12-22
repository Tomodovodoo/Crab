use crab_core::{Observation, Player, Rack, Seat, World};

fn rack(tiles: &[u8]) -> Rack {
    let mut counts = [0; 27];
    for &tile in tiles {
        counts[usize::from(tile)] += 1;
    }
    counts
}

// An opening position. Each private history records the player's initial deal.
fn opening(hands: [Vec<u8>; 2]) -> World<[i16; 2], Vec<u8>> {
    let distribution: Rack = [
        9, 2, 2, 4, 12, 2, 3, 2, 9, 1, 1, 4, 2, 6, 8, 2, 1, 6, 4, 6, 4, 2, 2, 1, 2, 1, 2,
    ];
    let players = hands.map(|tiles| Player {
        rack: rack(&tiles),
        private_history: tiles,
    });
    let mut bag = Vec::new();
    for (tile, count) in distribution.into_iter().enumerate() {
        let remaining = count - players[0].rack[tile] - players[1].rack[tile];
        bag.extend(std::iter::repeat_n(tile as u8, usize::from(remaining)));
    }
    World {
        public: [0, 0],
        players,
        bag,
    }
}

// Exercise every input, including private history. New observation fields require
// an explicit decision here. The learned policy will consume the same projection.
fn probe(view: Observation<'_, [i16; 2], Vec<u8>>) -> Vec<u8> {
    let Observation {
        public,
        own,
        unseen,
        opponent_rack_size,
        bag_size,
    } = view;
    let mut bytes = Vec::new();
    for score in public {
        bytes.extend(score.to_le_bytes());
    }
    bytes.extend(own.rack);
    bytes.extend(&own.private_history);
    bytes.extend(unseen);
    bytes.extend(opponent_rack_size.to_le_bytes());
    bytes.extend(bag_size.to_le_bytes());
    bytes
}

#[test]
fn hidden_redeals_preserve_actor_bytes_for_either_seat() {
    let ours = vec![0, 2, 4, 8, 11, 17, 19];
    let first_deal = vec![1, 3, 6, 13, 14, 18, 26];
    let second_deal = vec![0, 4, 4, 8, 16, 19, 25];
    for actor in 0..2 {
        let make = |other: Vec<u8>| {
            if actor == 0 {
                opening([ours.clone(), other])
            } else {
                opening([other, ours.clone()])
            }
        };
        let seat = || {
            if actor == 0 {
                Seat::First
            } else {
                Seat::Second
            }
        };
        let a = make(first_deal.clone());
        let mut b = make(second_deal.clone());
        b.bag.reverse();
        let expected = probe(a.observation(seat()));
        assert_eq!(expected, probe(b.observation(seat())));
        // The redeal is observable to the player whose own rack changed.
        let other = || {
            if actor == 0 {
                Seat::Second
            } else {
                Seat::First
            }
        };
        assert_ne!(probe(a.observation(other())), probe(b.observation(other())));
    }
}
