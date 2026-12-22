use anyhow::{Context, Result, bail, ensure};
mod macondo_ml;
mod siu;
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    path::Path,
    process::{Child, Command, Stdio},
    sync::mpsc::{self, Receiver, RecvTimeoutError},
    thread,
    time::{Duration, Instant},
};

const MACONDO_SCRIPT: &str = r#"
local m = require('macondo')
for request in io.lines() do
    local mode, ms, bag, pos = request:match('^(%a+) (%d+) (%d+) (.+)$')
    local threads = os.getenv("ARENA_SEARCH_THREADS")
    local prior, play, rack = pos:match('^([^|]+)|([^|]+)|([^|]+)$')
    local inference = ''
    if prior then
        m.load('cgp ' .. prior .. ' lex NWL23;')
        assert(m.commit(play), 'public move replay failed')
        assert(not m.rack(rack):match('^ERROR:'), 'actor rack rejected')
        local seconds = math.floor(ms/3000)
        local result = m.infer('-threads ' .. threads .. ' -time ' .. seconds)
        assert(not result:match('^ERROR:'), result)
        local count = result:match('Complete posterior over (%d+) leaves') or result:match('Inferred (%d+)')
        if result:match('No inference details') then count = '0' end
        assert(count, 'missing inference summary')
        print('ARENA_INFER_COUNT ' .. count)
        if tonumber(count) > 0 then inference = ' -useinferences weightedrandomracks' end
        ms = ms - 1000*seconds
    else
        m.load('cgp ' .. pos .. ' lex NWL23;')
    end
    if mode == 'peg' or mode == 'elitepeg' then
        local depth = 5
        if mode == 'elitepeg' then
            local a, b = pos:match(' (%-?%d+)/(%-?%d+) %d+$')
            local margin = math.abs(tonumber(a) - tonumber(b))
            depth = margin >= 100 and 2 or margin >= 75 and 3 or margin >= 50 and 4 or 5
        end
        -- gen clamps its argument to the generated list length. Keep every
        -- raw score for resolving the PEG winner, even on an open board.
        print(m.gen('2147483647'))
        print(m.peg('-endgameplies ' .. depth .. ' -early-cutoff true -threads ' .. threads .. ' -maxtime ' .. math.floor(ms/1000)))
    elseif mode == 'mid' or mode == 'late' then
        print(m.gen('100'))
        local depth = mode == 'late' and tonumber(bag)+7 or 5
        print(m.sim('-plies ' .. depth .. ' -threads ' .. threads .. ' -stop 99 -stoprule bai -stopcap 1000 -maxtime ' .. ms/1000 .. inference))
    elseif mode == 'strongend' then
        print(m.gen('1'))
        print(m.endgame('-plies 16 -prevent-slowroll true -threads ' .. threads .. ' -maxtime ' .. ms/1000))
    elseif mode == 'end' then
        print(m.gen('1'))
        print(m.endgame('-plies 16 -threads 1 -maxtime ' .. ms/1000 .. ' -disable-tt true'))
    elseif mode == 'static' then
        print(m.gen('1'))
    else
        print(m.gen(mode == 'mc' and '16' or '12'))
        print(m.sim('-plies ' .. (mode == 'mc' and 4 or 2) .. ' -threads 1 -stop 99 -stoprule bai -maxtime ' .. ms/1000 .. ' -stopcap ' .. ms))
    end
    print('ARENA_END')
    io.flush()
end
"#;

// Macondo prints play-through letters in parentheses in a ranked row,
// and dots in its winner line. Match whole tokens, including blank case.
fn macondo_winner(row: &str, winner: &str) -> bool {
    let tokens = winner.split_whitespace().count();
    let matches = |text: &str| {
        text.split_whitespace()
            .take(tokens)
            .eq(winner.split_whitespace())
    };
    if matches(row) {
        return true;
    }
    let mut through = false;
    let normalized: String = row
        .chars()
        .filter_map(|c| match c {
            '(' => {
                through = true;
                None
            }
            ')' => {
                through = false;
                None
            }
            _ if through => Some('.'),
            _ => Some(c),
        })
        .collect();
    matches(&normalized)
}

pub struct History {
    pub cgp: String,
    pub play: String,
    pub rack: String,
}

pub struct Search {
    child: Child,
    lines: Receiver<String>,
    reader: Option<thread::JoinHandle<()>>,
    macondo: bool,
    threads: usize,
}

impl Search {
    pub fn process(&self) -> &Child {
        &self.child
    }

    pub fn start(
        engine: &str,
        exe: &Path,
        data: &Path,
        dir: &Path,
        threads: usize,
        strong: bool,
    ) -> Result<Self> {
        if engine == "macondo-siu" {
            return Self::start_siu(exe, data, dir, threads);
        }
        let macondo = matches!(engine, "macondo" | "macondo-ml");
        let mut cmd = Command::new(exe);
        cmd.env("ARENA_SEARCH_THREADS", threads.to_string());
        if engine == "macondo-ml" {
            cmd.env("MACONDO_DATA_PATH", data);
        }
        if strong && macondo {
            cmd.env("GOMAXPROCS", threads.to_string())
                .env("MACONDO_TTABLE_MEM_FRACTION", "0.01");
        }
        if macondo {
            fs::write(dir.join("search.lua"), MACONDO_SCRIPT)?;
            cmd.args(["script", "search.lua"]);
        } else {
            cmd.args(["set", "-path"])
                .arg(data)
                .args(["-lex", "NWL23", "-threads"])
                .arg(threads.to_string());
            // MAGPIE budgets automatic tables before the first turn. Apply
            // our solver RAM limit now, or the default reservation can leave
            // no room for even the word map. Require staged tables when present.
            if strong && data.join("lexica/NWL23.NWL23.rit").is_file() {
                cmd.args(["-ttfraction", "0.01", "-wmp", "true", "-rit", "true",
                    "-ritmmap", "true", "-savesettings", "false"]);
            }
        }
        let mut session = Self::spawn(cmd, dir, threads, macondo)?;
        let pos = format!("{}15 ABCDEFG/ 0/0 0", "15/".repeat(14));
        session
            .choose(
                &pos,
                86,
                None,
                50,
                "mc",
                Instant::now() + Duration::from_secs(10),
            )?
            .context("warmup timed out")?;
        Ok(session)
    }

    fn spawn(mut cmd: Command, dir: &Path, threads: usize, macondo: bool) -> Result<Self> {
        let mut child = cmd
            .current_dir(dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()?;
        let stdout = child.stdout.take().unwrap();
        let (send, lines) = mpsc::channel();
        let reader = thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                if send.send(line).is_err() {
                    break;
                }
            }
        });
        Ok(Self {
            child,
            lines,
            reader: Some(reader),
            macondo,
            threads,
        })
    }

    pub fn choose(
        &mut self,
        pos: &str,
        bag: usize,
        history: Option<&History>,
        ms: u64,
        mode: &str,
        deadline: Instant,
    ) -> Result<Option<String>> {
        // Give the static leader a slot in the first timed PEG stage. Read the
        // generated move from this position before issuing the solver command.
        let mut protected = None;
        let start = Instant::now();
        if mode == "guardpeg" {
            let input = self.child.stdin.as_mut().context("closed engine input")?;
            writeln!(input, "cgp {pos} -lex NWL23\ngen -numplays 1\nhelp tlim")?;
            input.flush()?;
            let Some(generated) = self.read_output(deadline)? else {
                return Ok(None);
            };
            let row = generated
                .lines()
                .find_map(|l| l.split_once("1: ").map(|(_, r)| r.trim()))
                .context("missing generated PEG leader")?;
            let mut fields = row.split_whitespace();
            let coord = fields.next().context("missing generated PEG coordinate")?;
            let play = if coord.trim_matches(['(', ')']).eq_ignore_ascii_case("pass") {
                "pass".to_string()
            } else {
                let word = fields.next().context("missing generated PEG word")?;
                format!("{coord}.{}", word.replace(['(', ')'], ""))
            };
            protected = Some((play, row.to_string()));
        }
        let input = self.child.stdin.as_mut().context("closed engine input")?;
        if self.macondo {
            if let Some(h) = history {
                writeln!(input, "{mode} {ms} {bag} {}|{}|{}", h.cgp, h.play, h.rack)?;
            } else {
                writeln!(input, "{mode} {ms} {bag} {pos}")?;
            }
        } else {
            let secs = ms as f64 / 1000.;
            let threads = self.threads;
            if let Some(h) = history {
                writeln!(
                    input,
                    "cgp {} -lex NWL23\ncommit {}\nrack {}",
                    h.cgp, h.play, h.rack
                )?;
            } else if protected.is_none() {
                writeln!(input, "cgp {pos} -lex NWL23")?;
            }
            let inference = if history.is_some() {
                " - -sinfer true"
            } else {
                " -sinfer false"
            };
            let command = match mode {
                "strongend" => format!(
                    "gen -numplays 1\nendgame -threads {threads} -eplies 25 -etlim {secs:.3} -ttfraction 0.01"
                ),
                "guardpeg" => {
                    let (play, row) = protected.as_ref().context("missing PEG leader")?;
                    let remaining = Duration::from_millis(ms).saturating_sub(start.elapsed());
                    if remaining.as_millis() == 0 {
                        return Ok(Some(format!("{row} [peg-no-result]")));
                    }
                    format!(
                        "peg all {play} -threads {threads} -pegtlim {:.3} -pegjson true -ttfraction 0.01",
                        remaining.as_secs_f64()
                    )
                }
                "peg" => format!(
                    "gen -numplays 1\npeg all -threads {threads} -pegtlim {secs:.3} -pegjson true -ttfraction 0.01"
                ),
                "mid" | "late" => format!(
                    "gen -numplays 100\nsim{inference} -plies {} -threads {threads} -tlim {secs:.3}",
                    if mode == "late" { bag + 7 } else { 5 }
                ),
                "end" => {
                    format!(
                        "gen -numplays 1\nendgame -threads 1 -eplies 16 -etlim {secs:.3} -ttfraction 0.001"
                    )
                }
                "static" => "gen -numplays 1".into(),
                "mc" => format!("gen -numplays 16\nsim -plies 4 -threads 1 -tlim {secs:.3}"),
                _ => format!("gen -numplays 12\nsim -plies 2 -threads 1 -tlim {secs:.3}"),
            };
            writeln!(input, "{command}\nhelp tlim")?;
        }
        input.flush()?;
        let Some(output) = self.read_output(deadline)? else {
            return Ok(None);
        };
        let no_pv = matches!(mode, "end" | "strongend")
            && output.lines().any(|line| {
                matches!(
                    line.trim(),
                    "ERROR: the endgame search stopped before it found any move; give it more time"
                        | "No principal variation available."
                )
            });
        if no_pv {
            let row = output
                .lines()
                .rev()
                .find_map(|l| l.split_once("1: ").map(|(_, r)| r.trim()))
                .context("missing pre-generated no-PV move")?;
            return Ok(Some(format!("{row} [endgame-no-pv]")));
        }
        if mode == "static" {
            return Ok(Some(
                output
                    .lines()
                    .rev()
                    .find_map(|l| l.split_once("1: ").map(|(_, r)| r.trim().to_string()))
                    .context("missing static move")?,
            ));
        }
        if matches!(mode, "peg" | "guardpeg" | "elitepeg") {
            if self.macondo {
                return macondo_peg_result(&output).map(Some);
            }
            let json = output
                .lines()
                .rev()
                .find_map(|l| l.trim().strip_prefix("peginfo "))
                .with_context(|| format!("missing PEG result: {output}"))?;
            let info: serde_json::Value = serde_json::from_str(json)?;
            let entries = info["entries"].as_array().context("PEG entries")?;
            // A timed PEG can say done=true after evaluating only a prefix.
            // Keep the work counts at each depth alongside the selected move.
            let coverage = &info["stages"];
            let guard = protected
                .as_ref()
                .map_or(String::new(), |(mv, _)| format!(" [protected={mv}]"));
            if let Some(best) = entries.first() {
                return Ok(Some(format!(
                    "{} {} [peg]{guard} [stages={coverage}]",
                    best["move"].as_str().context("PEG move")?,
                    best["score"].as_i64().context("PEG score")?
                )));
            }
            if let Some((_, row)) = &protected {
                return Ok(Some(format!(
                    "{row} [peg-no-result]{guard} [stages={coverage}]"
                )));
            }
            let row = output
                .lines()
                .find_map(|l| l.split_once("1: ").map(|(_, r)| r.trim()))
                .context("empty PEG and missing generated move")?;
            return Ok(Some(format!(
                "{row} [peg-no-result]{guard} [stages={coverage}]"
            )));
        }
        if matches!(mode, "end" | "strongend") {
            let row = if self.macondo {
                let first = output
                    .lines()
                    .find_map(|l| l.trim().strip_prefix("1)"))
                    .with_context(|| format!("missing endgame PV: {output}"))?
                    .trim();
                let (mv, score) = first.rsplit_once(' ').context("missing PV score")?;
                format!("{mv} {}", score.trim_matches(['(', ')']))
            } else {
                let pv = output
                    .lines()
                    .skip_while(|l| !l.trim_start().starts_with("Play "))
                    .nth(1)
                    .with_context(|| format!("missing endgame PV: {output}"))?;
                pv.trim().to_string()
            };
            return Ok(Some(row));
        }
        if self.macondo {
            let (_, sim) = output
                .split_once("Sim winner:")
                .with_context(|| format!("missing simulation result: {output}"))?;
            let mut lines = sim.lines();
            let winner = lines.next().context("missing winner")?.trim();
            let row = lines
                .skip_while(|l| !l.contains("Iters"))
                .nth(1)
                .context("empty simulation table")?
                .trim();
            ensure!(
                macondo_winner(row, winner),
                "simulation winner {winner} disagrees with {row}"
            );
            Ok(Some(if history.is_some() {
                let count = output
                    .lines()
                    .find_map(|l| l.trim().strip_prefix("ARENA_INFER_COUNT "))
                    .context("missing Macondo inference count")?
                    .parse::<usize>()?;
                if count == 0 {
                    format!("{row} [inference-count=0]")
                } else {
                    format!("{row} [inference-count={count}] [inferred]")
                }
            } else {
                row.into()
            }))
        } else {
            magpie_sim_result(&output, history.is_some()).map(Some)
        }
    }
    fn read_output(&self, deadline: Instant) -> Result<Option<String>> {
        let mut output = String::new();
        loop {
            match self
                .lines
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            {
                Ok(line) => {
                    let done = if self.macondo {
                        line.trim() == "ARENA_END"
                    } else {
                        line.contains("Used by: simulate, gsimulate")
                    };
                    if done {
                        break;
                    }
                    output.push_str(&line);
                    output.push('\n');
                }
                Err(RecvTimeoutError::Timeout) => return Ok(None),
                Err(RecvTimeoutError::Disconnected) => bail!("search engine exited: {output}"),
            }
        }
        Ok(Some(output))
    }
}

fn macondo_peg_result(output: &str) -> Result<String> {
    let winner = output
        .lines()
        .find_map(|l| l.trim().strip_prefix("Winner: "))
        .with_context(|| {
            format!(
                "missing PEG winner: {}",
                output.lines().rev().take(6).collect::<Vec<_>>().join(" ")
            )
        })?;
    // Macondo's solver can include pass even when gen omitted it.
    // Its raw play score is always zero.
    if winner.trim().eq_ignore_ascii_case("(Pass)") {
        return Ok("(Pass) 0 [peg]".into());
    }
    for l in output.lines() {
        if let Some((rank, row)) = l.trim().split_once(": ") {
            if rank.parse::<usize>().is_ok() && macondo_winner(row, winner) {
                return Ok(format!("{} [peg]", row.trim()));
            }
        }
    }
    bail!("PEG winner missing from generated moves: {winner}");
}

fn magpie_sim_result(output: &str, inference: bool) -> Result<String> {
    let (_, table) = output
        .rsplit_once("P1-BP")
        .with_context(|| format!("missing MAGPIE simulation table: {output}"))?;
    let count = |name| {
        table.lines().find_map(|l| {
            l.split_once(name)
                .and_then(|(_, n)| n.split_whitespace().next())
                .and_then(|n| n.parse::<usize>().ok())
        })
    };
    let iterations = count("Iters:").context("incomplete simulation")?;
    let row = table
        .lines()
        .find_map(|l| l.split_once("1: ").map(|(_, v)| v.trim()))
        .context("missing ranked simulation row")?;
    let census = table
        .lines()
        .find_map(|line| line.split_once("Census:"))
        .map(|(_, value)| value.trim());
    let mut result = format!("{row} [sim-iters={iterations}]");
    if let Some(state @ ("on" | "off")) = census {
        result.push_str(&format!(" [census={state}]"));
    }
    if !inference {
        return Ok(result);
    }
    match count("Infer:").context("missing MAGPIE inference count")? {
        0 => {
            ensure!(
                iterations > 0,
                "MAGPIE supplied no simulation or inference samples"
            );
            Ok(format!("{result} [inference-count=0]"))
        }
        n => Ok(format!("{result} [inference-count={n}] [inferred]")),
    }
}

impl Drop for Search {
    fn drop(&mut self) {
        drop(self.child.stdin.take());
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
    }
}
