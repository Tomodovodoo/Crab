//! `crab import FILE [--name NAME]`: a plain word list becomes a lexicon.
//!
//! One word starts each line; what follows it (a definition, a number, more
//! columns) is ignored. A file of nothing but words, several to a line, works
//! too. The word graph goes to Crab's own folder as `NAME.kwg`, where every
//! command finds it as `--lexicon NAME`.
use super::{Engine, Sink, emit};
use anyhow::{Result, anyhow, bail, ensure};
use crab_arena::lexica;
use crab_core::movegen::{Kwg, build};
use std::{
    collections::HashSet,
    path::{Path, PathBuf},
};

pub const HELP: &[(&str, &str, &str)] = &[(
    "import",
    "use your own word list",
    "import FILE [--name NAME]\n\
     Makes a lexicon from a text file with one word on each line. Upper or lower case, empty\n\
     lines and a definition after the word are all fine. The name is the file's name unless you\n\
     give one. Then `lexicon NAME` here, or `--lexicon NAME` on the command line, plays with it.\n\
     Example: import words.txt --name CLUB",
)];

/// No word list is near this size.
const LARGEST: u64 = 64 << 20;

/// What a list held and where its lexicon went.
pub struct Imported {
    pub name: String,
    pub words: usize,
    /// Lines left out: how many, why, and the first one.
    pub skipped: Vec<(usize, &'static str, String)>,
    pub kwg: PathBuf,
}

impl std::fmt::Display for Imported {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = if self.words == 1 { "" } else { "s" };
        writeln!(f, "{}: {} word{s}, saved as {}", self.name, thousands(self.words), self.kwg.display())?;
        for (n, why, first) in &self.skipped {
            writeln!(f, "  left out {}: {why} (the first: {first})", thousands(*n))?;
        }
        Ok(())
    }
}

fn thousands(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, d) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(d);
    }
    out
}

/// The text of a file as word lists come: UTF-8, UTF-16 with its mark
/// (Notepad's "Unicode"), or an older 8-bit code, whose A to Z are the same.
fn text(bytes: &[u8]) -> Option<String> {
    let wide = |from: fn([u8; 2]) -> u16| {
        let units: Vec<u16> = bytes[2..].chunks_exact(2).map(|b| from([b[0], b[1]])).collect();
        String::from_utf16_lossy(&units)
    };
    match bytes {
        [0xff, 0xfe, ..] => Some(wide(u16::from_le_bytes)),
        [0xfe, 0xff, ..] => Some(wide(u16::from_be_bytes)),
        _ if bytes.contains(&0) || bytes.starts_with(b"%PDF") || bytes.starts_with(b"PK\x03\x04") => None,
        _ => Some(String::from_utf8_lossy(bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes)).into_owned()),
    }
}

const NO_WORD: &str = "the line does not start with a word";
const FOREIGN: &str = "letters other than A to Z";
const SHORT: &str = "a single letter";
const LONG: &str = "more than 15 letters, too long for the board";
const REPEATED: &str = "the word came before";
const HEADING: &str = "a heading";

/// The word a line starts with, or why there is none.
fn first_word(line: &str) -> std::result::Result<String, &'static str> {
    let line = line.trim_start_matches('"');
    let end = line.find(|c: char| !c.is_alphabetic() && c != '\u{fffd}').unwrap_or(line.len());
    let (word, rest) = line.split_at(end);
    // Study tools mark words of one dictionary with a sign after the word.
    let rest = rest.trim_start_matches(['#', '+', '$']);
    if word.is_empty() || !(rest.is_empty() || rest.starts_with(|c: char| c.is_whitespace() || "\",;:|=([/".contains(c))) {
        Err(NO_WORD)
    } else if !word.bytes().all(|b| b.is_ascii_alphabetic()) {
        Err(FOREIGN)
    } else if word.len() < *build::LENGTHS.start() {
        Err(SHORT)
    } else if word.len() > *build::LENGTHS.end() {
        Err(LONG)
    } else {
        Ok(word.to_ascii_uppercase())
    }
}

/// Whether the lines hold several words each and nothing else: every line is
/// words in alphabetical order, which definitions never all are.
fn columns(lines: &[(usize, &str)]) -> bool {
    let mut wide = false;
    lines.iter().all(|(_, line)| {
        let words: Vec<String> = line.split([' ', '\t', ',', ';']).filter(|w| !w.is_empty()).map(str::to_ascii_uppercase).collect();
        wide |= words.len() > 2;
        words.iter().all(|w| w.bytes().all(|b| b.is_ascii_uppercase())) && words.is_sorted()
    }) && wide
}

/// The words of a list and the lines left out, or why it is no word list.
#[allow(clippy::type_complexity)]
fn read_list(text: &str) -> std::result::Result<(Vec<String>, Vec<(usize, &'static str, String)>), String> {
    let lines: Vec<(usize, &str)> = text.lines().enumerate().map(|(i, l)| (i + 1, l.trim()))
        .filter(|(_, l)| !l.is_empty() && !l.starts_with('#') && !l.starts_with("//")).collect();
    if lines.is_empty() {
        return Err("the file is empty".into());
    }
    let entries: Vec<(usize, &str)> = if columns(&lines) {
        lines.iter().flat_map(|&(n, l)| l.split([' ', '\t', ',', ';']).filter(|w| !w.is_empty()).map(move |w| (n, w))).collect()
    } else {
        lines
    };
    let mut words = Vec::new();
    let mut seen = HashSet::new();
    let mut skipped: Vec<(usize, &'static str, String)> = Vec::new();
    // "Collins Scrabble Words (2019). 279,496 words.", an empty line, the list.
    let heading = matches!(entries[..], [(a, line), (b, _), (c, _), ..] if line.contains(' ') && b > a + 1 && c == b + 1);
    for (i, &(n, line)) in entries.iter().enumerate() {
        let why = match first_word(line) {
            _ if heading && i == 0 => HEADING,
            Ok(word) if seen.insert(word.clone()) => {
                words.push(word);
                continue;
            }
            Ok(_) => REPEATED,
            Err(why) => why,
        };
        match skipped.iter_mut().find(|s| s.1 == why) {
            Some(s) => s.0 += 1,
            None => {
                let shown: String = line.chars().filter(|c| !c.is_control()).take(40).collect();
                skipped.push((1, why, format!("line {n}, {shown:?}")));
            }
        }
    }
    let count = |why| skipped.iter().find(|s| s.1 == why).map_or(0, |s| s.0);
    let first = |why| skipped.iter().find(|s| s.1 == why).map_or("", |s| s.2.as_str());
    let total = thousands(entries.len());
    if count(FOREIGN) * 2 > entries.len() {
        return Err(format!("{} of its {total} lines have {FOREIGN} ({}); Crab plays the English game", thousands(count(FOREIGN)), first(FOREIGN)));
    }
    if words.is_empty() || count(NO_WORD) * 2 > entries.len() {
        let (why, n) = skipped.iter().map(|s| (s.1, s.0)).max_by_key(|s| s.1).unwrap_or((NO_WORD, 0));
        return Err(format!("{} of its {total} lines hold no word Crab can use: {why} ({})", thousands(n), first(why)));
    }
    // Prose starts line after line with "the" and "and"; a list does not.
    if entries.len() > 40 && count(REPEATED) * 2 > entries.len() {
        return Err(format!("{} of its {total} lines start with a word that came before, so it looks like a text, not a list", thousands(count(REPEATED))));
    }
    skipped.sort_by_key(|s| std::cmp::Reverse(s.0));
    Ok((words, skipped))
}

/// The lexicon name for a file or a `--name`.
fn lexicon_name(file: &Path, name: Option<&str>) -> Result<String> {
    let allowed = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '-';
    let name = match name {
        Some(n) => {
            ensure!(!n.is_empty() && !n.starts_with('-') && n.chars().all(allowed), "usage --name takes letters, digits, _ and -, not {n:?}");
            n.to_ascii_uppercase()
        }
        None => {
            let stem = file.file_stem().map(|s| s.to_string_lossy().to_ascii_uppercase()).unwrap_or_default();
            let name: String = stem.chars().map(|c| if allowed(c) { c } else { '_' }).collect();
            let name = name.trim_matches(['_', '-']).to_string();
            ensure!(!name.is_empty(), "usage the file's name gives no lexicon name: add --name NAME (letters A to Z, digits, _ and -)");
            name
        }
    };
    // The same name must mean the same words on every computer.
    ensure!(!lexica::fetchable(&name),
        "usage {name} is the name of a published word list: give yours another one with --name, for example --name MY{name}");
    Ok(name)
}

/// Make a lexicon of the word list (or the word graph, `.kwg`) in `file` and
/// save it in Crab's own folder.
pub fn import(file: &Path, name: Option<&str>) -> Result<Imported> {
    let name = lexicon_name(file, name)?;
    let shown = file.display();
    let unread = |e: std::io::Error| anyhow!("x-crab-data-read-failed {shown}: {e}");
    let meta = std::fs::metadata(file).map_err(unread)?;
    ensure!(meta.is_file(), "x-crab-data-read-failed {shown} is a folder, not a file");
    ensure!(meta.len() <= LARGEST, "x-crab-data-invalid {shown} is no word list: it is larger than {} MB", LARGEST >> 20);
    let bytes = std::fs::read(file).map_err(unread)?;
    let text = if file.extension().is_some_and(|e| e.eq_ignore_ascii_case("kwg")) {
        Kwg::from_bytes(&bytes).map_err(|e| anyhow!("x-crab-data-invalid {shown}: {e}"))?.word_list().join("\n")
    } else {
        text(&bytes).ok_or_else(|| anyhow!("x-crab-data-invalid {shown} is not a text file: save the list as plain text (.txt), one word on each line"))?
    };
    let (words, skipped) = read_list(&text).map_err(|e| anyhow!("x-crab-data-invalid {shown} is no word list: {e}"))?;
    let graph = build::kwg_bytes(&words).map_err(|e| anyhow!("x-crab-data-invalid {shown}: {e}"))?;
    let kwg = lexica::save(&format!("{name}.kwg"), &graph)?;
    Ok(Imported { name, words: words.len(), skipped, kwg })
}

/// FILE and NAME of `import FILE [--name NAME]`. In the console a path with
/// spaces needs no quotes.
fn arguments(args: &[&str], console: bool) -> Result<(PathBuf, Option<String>)> {
    const USAGE: &str = "usage import FILE [--name NAME]";
    let (mut file, mut name) = (Vec::new(), None);
    let mut it = args.iter();
    while let Some(&a) = it.next() {
        match a {
            "--name" => name = Some(it.next().ok_or_else(|| anyhow!("{USAGE}: --name needs a name"))?.to_string()),
            _ if a.starts_with("--") => bail!("{USAGE}: {a} is no option of import"),
            _ => file.push(a),
        }
    }
    ensure!(!file.is_empty(), "{USAGE}: a text file with one word on each line");
    ensure!(console || file.len() == 1, "{USAGE}: one file at a time, and quotes around a path with spaces");
    Ok((PathBuf::from(file.join(" ").trim_matches('"')), name))
}

/// `crab import ...`
pub fn run(args: &[String]) -> Result<()> {
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (file, name) = arguments(&args, false)?;
    let made = import(&file, name.as_deref())?;
    print!("{made}");
    println!("Use it with --lexicon {}, for example: crab --lexicon {}", made.name, made.name);
    Ok(())
}

/// `import ...` in the console.
pub fn console(e: &mut Engine, words: &[&str], out: &Sink) -> Option<Result<()>> {
    let ["import", args @ ..] = words else { return None };
    Some(arguments(args, true).and_then(|(file, name)| import(&file, name.as_deref())).and_then(|made| {
        if e.lexicon == made.name {
            e.reload(&made.name)?;
            emit(out, &format!("{made}It is the word list in use."));
        } else {
            e.library.remove(&made.name);
            emit(out, &format!("{made}Type `lexicon {}` to play with it.", made.name));
        }
        Ok(())
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lists_as_people_have_them() {
        let read = |bytes: &[u8]| read_list(&text(bytes).unwrap()).unwrap();
        // A byte-order mark, Windows line ends, blank lines, a comment, both
        // cases, definitions, quotes, a study mark and every kind of fault.
        let (words, skipped) = read(
            b"\xef\xbb\xbf# my list\r\n\r\naa\r\nAAH to exclaim [v AAHED]\r\n\"cat\",\"a feline\"\r\ndog;a canine\r\nqi#\r\nA\r\n\
              don't\r\ncaf\xc3\xa9\r\naa\r\nabcdefghijklmnop\r\n",
        );
        assert_eq!(words, ["AA", "AAH", "CAT", "DOG", "QI"]);
        let mut faults: Vec<_> = skipped.iter().map(|s| (s.0, s.1)).collect();
        faults.sort();
        let mut wanted = vec![(1, SHORT), (1, NO_WORD), (1, FOREIGN), (1, REPEATED), (1, LONG)];
        wanted.sort();
        assert_eq!(faults, wanted);
        assert!(skipped.iter().any(|s| s.2 == "line 9, \"don't\""), "{skipped:?}");
        // Notepad's "Unicode", and several words to a line.
        let wide: Vec<u8> = [0xff, 0xfe].into_iter().chain("aa\r\nab\r\n".encode_utf16().flat_map(u16::to_le_bytes)).collect();
        assert_eq!(read(&wide).0, ["AA", "AB"]);
        assert_eq!(read(b"Collins Words (2019). 2 words.\n\naa\nab\n").0, ["AA", "AB"]);
        assert_eq!(read(b"aa aah aahed\nab aba abaca\n").0, ["AA", "AAH", "AAHED", "AB", "ABA", "ABACA"]);
    }

    #[test]
    fn nonsense_is_refused_with_its_reason() {
        let why = |t: &str| read_list(t).unwrap_err();
        assert_eq!(why(" \n\n"), "the file is empty");
        assert!(why("<html>\n<head>\n<title>words</title>\ntext\n").contains("3 of its 4 lines"));
        assert!(why("слово\nдом\nкот\n").contains("English"));
        assert!(why(&"the cat sat\nand so on\nthe dog too\n".repeat(20)).contains("looks like a text"));
        assert!(text(b"PK\x03\x04 a spreadsheet").is_none() && text(b"wOF2\0\0").is_none());
    }

    #[test]
    fn a_name_is_the_files_own_and_never_a_published_one() {
        let name = |f: &str, n| lexicon_name(Path::new(f), n);
        assert_eq!(name("lists/my words (2).txt", None).unwrap(), "MY_WORDS__2");
        assert_eq!(name("words.txt", Some("club-24")).unwrap(), "CLUB-24");
        assert!(name("слова.txt", None).is_err() && name("w.txt", Some("a/b")).is_err());
        assert!(name("NWL23.txt", None).unwrap_err().to_string().contains("--name MYNWL23"));
        assert_eq!(name("enable.txt", None).unwrap(), "ENABLE");
    }
}
