use super::*;

#[derive(Deserialize)]
#[serde(rename_all="lowercase")]
pub(super) enum Played { Pass, Place([u16;7]), Exchange(crab_core::Rack) }
#[derive(Deserialize)]
pub(super) struct PlayedTurn { pub(super) ply:usize, pub(super) seat:usize, pub(super) played:Played, pub(super) score:i32 }
#[derive(Deserialize)]
pub(super) struct Tape { pub(super) seed:u64, pub(super) leg:u8, pub(super) turns:Vec<serde_json::Value> }

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Entry {
    turns:Asset, pub(super) seed:u64, pub(super) ply:usize, bag:usize, band:[usize;2], leg:usize,
    #[serde(default)] offset:usize,
}

pub(super) fn restore(entry:&Entry, lex:&Kwg)->Result<(Referee,Vec<Turn>,[usize;2])> {
    restore_leg(entry, lex, 0)
}
pub(super) fn restore_leg(entry:&Entry, lex:&Kwg, leg:usize)->Result<(Referee,Vec<Turn>,[usize;2])> {
        ensure!(leg <= 1);
        let tape:Tape=serde_json::from_slice(&entry.turns.read()?)?;
        ensure!(entry.leg==0 && tape.leg==0 && entry.seed==tape.seed && entry.ply<tape.turns.len());
        // [2,7] is the shared late search: the entry is the first turn at bag 7 or less.
        ensure!(matches!(entry.band,[2,7]|[8,14]|[15,30]|[31,86]) && (entry.band[0]..=entry.band[1]).contains(&entry.bag));
        ensure!(entry.offset<=1 && entry.offset<=entry.ply && (entry.band!=[2,7] || entry.offset==0));
        let mover=entry.ply%2;
        let focal=mover ^ leg;
        let seats=[focal,1-focal];
        let mut game=Referee::new(entry.seed);
        let mut prefix=Vec::with_capacity(entry.ply);
        for (ply,raw) in tape.turns.into_iter().take(entry.ply).enumerate() {
            let t:PlayedTurn=serde_json::from_value(raw)?;
            let first=game.observation(Seat::First);
            let seat=first.public.turn;
            ensure!(t.ply==ply && t.seat==seat);
            if ply < entry.ply-entry.offset {
                ensure!(first.bag_size>entry.band[1]);
            } else {
                ensure!((entry.band[0]..=entry.band[1]).contains(&first.bag_size));
            }
            let racks=[arena_record::rack(first.own.rack),arena_record::rack(game.observation(Seat::Second).own.rack)];
            let action=match t.played { Played::Pass=>Action::Pass, Played::Place(p)=>Action::Place(p), Played::Exchange(r)=>Action::Exchange(r) };
            prefix.push(Turn {actor:seats[seat],cgp:arena_record::cgp(first.public,&racks[seat]),racks,
                bag_count:first.bag_size,elapsed_ns:0,cpu_ns:None,dispatch_unix_ms:None,budget_ms:None,grant:None,
                row:Some(render_row(action,t.score,"recorded-prefix")),readable:None,belief_used:None});
            ensure!(game.play(action.try_into().map_err(anyhow::Error::msg)?,|w|lex.contains_word(w)).map_err(anyhow::Error::msg)?==t.score);
        }
        let first=game.observation(Seat::First);
        ensure!(!first.public.terminal && first.public.turn==mover && first.bag_size==entry.bag);
        Ok((game,prefix,seats))
    }
