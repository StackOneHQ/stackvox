//! Port of `stackvox/text.py` at its default settings: Markdown and engineering
//! shorthand into words espeak reads properly. The reasons behind each rule are in the
//! Python; `compare.py` checks the two agree.

use std::sync::LazyLock;

use fancy_regex::{Regex, Replacer};

type Captures<'text> = fancy_regex::Captures<'text, str>;

macro_rules! regex {
    ($pattern:expr) => {{
        static REGEX: LazyLock<Regex> =
            LazyLock::new(|| Regex::new($pattern).expect("valid pattern"));
        &*REGEX
    }};
}

const ABBREVIATIONS: &[(&str, &str)] = &[
    ("lmk", "let me know"),
    ("iirc", "if I recall correctly"),
    ("afaik", "as far as I know"),
    ("idk", "I don't know"),
    ("tbh", "to be honest"),
    ("imo", "in my opinion"),
    ("btw", "by the way"),
    ("fyi", "F Y I"),
    ("asap", "as soon as possible"),
    ("wrt", "with respect to"),
    ("tl;dr", "too long, didn't read"),
    ("tldr", "too long, didn't read"),
];

const DEV_PRONUNCIATIONS: &[(&str, &str)] = &[
    ("ci/cd", "C I C D"),
    ("cli", "C L I"),
    ("ci", "C I"),
    ("ide", "I D E"),
    ("aws", "A.W.S."),
    ("uri", "U R I"),
    ("iam", "I.A.M."),
    ("saas", "sass"),
    ("paas", "pass"),
    ("tui", "T U I"),
    ("postgresql", "postgres"),
    ("kubectl", "kube control"),
    ("stackone", "stack one"),
    ("dedupe", "dee dupe"),
    ("deduped", "dee duped"),
    ("deduping", "dee duping"),
    ("dedupes", "dee dupes"),
    ("dedup", "dee dupe"),
];

/// Only these mark a dotted word as a filename, so prose like "os.path.join" is left alone.
const FILE_EXTENSIONS: &[&str] = &[
    "adoc",
    "astro",
    "bash",
    "bat",
    "bzl",
    "cc",
    "cfg",
    "cjs",
    "clj",
    "cljs",
    "cmake",
    "conf",
    "cpp",
    "cs",
    "css",
    "csv",
    "cxx",
    "dockerfile",
    "editorconfig",
    "el",
    "env",
    "erl",
    "ex",
    "exs",
    "fish",
    "gif",
    "gitignore",
    "go",
    "gql",
    "gradle",
    "graphql",
    "gz",
    "hpp",
    "htm",
    "html",
    "ini",
    "ipynb",
    "java",
    "jpeg",
    "jpg",
    "js",
    "json",
    "jsx",
    "kt",
    "kts",
    "less",
    "lock",
    "log",
    "lua",
    "md",
    "mdx",
    "mjs",
    "mk",
    "mp3",
    "npmrc",
    "nvmrc",
    "pdf",
    "php",
    "pl",
    "png",
    "properties",
    "proto",
    "ps1",
    "py",
    "pyi",
    "pyx",
    "rb",
    "rs",
    "rst",
    "sass",
    "scala",
    "scss",
    "sh",
    "sql",
    "svelte",
    "svg",
    "swift",
    "tar",
    "tex",
    "tf",
    "tfstate",
    "tfvars",
    "toml",
    "ts",
    "tsv",
    "tsx",
    "txt",
    "vim",
    "vue",
    "wav",
    "webp",
    "whl",
    "xml",
    "yaml",
    "yml",
    "zip",
    "zsh",
];

/// Product names that look like filenames.
const NOT_FILENAMES: &[&str] = &[
    "backbone.js",
    "ember.js",
    "next.js",
    "node.js",
    "nuxt.js",
    "vue.js",
];

/// Applied in order: abbreviations, then the dev terms.
static PRONUNCIATIONS: LazyLock<Vec<(Regex, &str)>> = LazyLock::new(|| {
    ABBREVIATIONS
        .iter()
        .chain(DEV_PRONUNCIATIONS)
        .map(|(written, spoken)| {
            let pattern = format!(r"(?i)\b{}\b", fancy_regex::escape(written));
            (Regex::new(&pattern).expect("valid pattern"), *spoken)
        })
        .collect()
});

const VERSION_OPERATORS: &[(&str, &str)] = &[
    (">=", "at least "),
    ("<=", "at most "),
    ("==", "exactly "),
    ("!=", "not equal to "),
    (">", "above "),
    ("<", "below "),
];

static OPERATORS: LazyLock<Vec<(Regex, &str)>> = LazyLock::new(|| {
    VERSION_OPERATORS
        .iter()
        .map(|(operator, spoken)| {
            let pattern = format!(r"(\S?){operator}\s*(?=v?\d)");
            (Regex::new(&pattern).expect("valid pattern"), *spoken)
        })
        .collect()
});

/// Order matters: currency and units go before decimals are split into words.
static UNITS: LazyLock<Vec<(Regex, &str)>> = LazyLock::new(|| {
    [
        (r"£\s?(\d[\d,]*(?:\.\d+)?)", "${1} pounds"),
        (r"\bkWh\b", "kilowatt hours"),
        (r"\bMPG\b", "miles per gallon"),
        (r"(\d)\s?kg\b", "${1} kilograms"),
        (r"(\d)\s?km\b", "${1} kilometres"),
        (r"(\d)p\b", "${1} pence"),
        (r"\s*÷\s*", " divided by "),
        (r"\s*×\s*", " times "),
        (r"\s*=\s*", " equals "),
        (r"~\s*(?=\d)", "about "),
    ]
    .into_iter()
    .map(|(pattern, spoken)| (Regex::new(pattern).expect("valid pattern"), spoken))
    .collect()
});

/// A pattern that gives up on pathological input leaves the text as it was.
fn replace(text: &str, pattern: &Regex, replacement: impl Replacer) -> String {
    pattern
        .try_replacen(text, 0, replacement)
        .map_or_else(|_| text.to_owned(), |replaced| replaced.into_owned())
}

fn matches(pattern: &Regex, text: &str) -> bool {
    pattern.is_match(text).unwrap_or(false)
}

fn group<'text>(captures: &Captures<'text>, index: usize) -> &'text str {
    captures.get(index).map_or("", |found| found.as_str())
}

/// Returns paragraphs separated by newlines, each ending in punctuation.
pub fn normalize(text: &str, markdown: bool) -> String {
    let paragraphs = if markdown {
        markdown_to_paragraphs(text)
    } else {
        regex!(r"\n\s*\n")
            .split(text)
            .filter_map(Result::ok)
            .map(|paragraph| paragraph.trim().to_owned())
            .collect()
    };
    paragraphs
        .iter()
        .map(|paragraph| shape_paragraph(paragraph))
        .filter(|paragraph| !paragraph.is_empty())
        .map(ensure_terminal_stop)
        .collect::<Vec<_>>()
        .join("\n")
}

fn shape_paragraph(text: &str) -> String {
    let text = speak_file_names(&speak_file_refs(text));
    // Before the units, whose "=" rule would split ">=".
    let text = speak_versions(&text);
    let text = replace(&text, regex!(r"(?<=\d),(?=\d)"), "");
    let mut text = shape_pauses(&text);
    for (pattern, spoken) in PRONUNCIATIONS.iter() {
        text = replace(&text, pattern, fancy_regex::NoExpand(spoken));
    }
    for (pattern, spoken) in UNITS.iter() {
        text = replace(&text, pattern, *spoken);
    }
    let text = decimals_to_words(&versions_to_words(&text));
    replace(&text, regex!(r"[ \t]{2,}"), " ").trim().to_owned()
}

fn ensure_terminal_stop(text: String) -> String {
    if text.ends_with(['.', '!', '?', ':', '…']) {
        text
    } else {
        text + "."
    }
}

fn shape_pauses(text: &str) -> String {
    let text = text.replace('→', " to ");
    let text = replace(&text, regex!(r"\s*[—–]\s*"), " ... ");
    let text = replace(&text, regex!(r"\s+--?\s+"), " ... ");
    replace(&text, regex!(r"(\w)\s*\("), "${1}, (")
}

fn speak_versions(text: &str) -> String {
    let mut text = text.to_owned();
    for (pattern, spoken) in OPERATORS.iter() {
        text = replace(&text, pattern, |captures: &Captures| {
            match group(captures, 1) {
                "" => (*spoken).to_owned(),
                boundary => format!("{boundary} {spoken}"),
            }
        });
    }
    let text = replace(
        &text,
        regex!(r"(?<![\w)])\^\s*(?=v?\d)"),
        "compatible with ",
    );
    let text = replace(
        &text,
        regex!(r"(?<![\w.])(v?\d+(?:\.\d+){1,3})([-+][0-9A-Za-z][0-9A-Za-z.-]*)(?![\w])"),
        |captures: &Captures| {
            let suffix = group(captures, 2)[1..].replace(['.', '-'], " ");
            format!("{}, {suffix}", group(captures, 1))
        },
    );
    replace(
        &text,
        regex!(r"(?<![\w.])(v?\d+(?:\.\d+)*)\.([xX*])(?![\w])"),
        "${1} dot ${2}",
    )
}

fn versions_to_words(text: &str) -> String {
    replace(
        text,
        regex!(r"(?<!\d)\d+(?:\.\d+){2,}(?!\d)"),
        |captures: &Captures| group(captures, 0).replace('.', " point "),
    )
}

fn decimals_to_words(text: &str) -> String {
    replace(text, regex!(r"(\d+)\.(\d+)"), |captures: &Captures| {
        let digits: Vec<String> = group(captures, 2).chars().map(String::from).collect();
        format!("{} point {}", group(captures, 1), digits.join(" "))
    })
}

fn speak_segment(segment: &str) -> String {
    segment.replace('-', " ")
}

fn speak_basename(name: &str) -> String {
    let (stem, extension) = name.rsplit_once('.').unwrap_or(("", name));
    // espeak reads "yml" as "immle".
    let extension = if extension.eq_ignore_ascii_case("yml") {
        "yaml"
    } else {
        extension
    };
    stem.split('.')
        .chain([extension])
        .map(speak_segment)
        .collect::<Vec<_>>()
        .join(" dot ")
}

fn speak_dirs(path: &str) -> String {
    path.split('/')
        .filter(|segment| !segment.is_empty() && *segment != ".")
        .map(|segment| match segment {
            "~" => "home".to_owned(),
            ".." => "dot dot".to_owned(),
            _ => match segment.strip_prefix('.') {
                Some(hidden) => format!("dot {}", speak_segment(hidden)),
                None => speak_segment(segment),
            },
        })
        .collect::<Vec<_>>()
        .join(" slash ")
}

fn is_filename(basename: &str) -> bool {
    let basename = basename.to_lowercase();
    let extension = basename.rsplit('.').next().unwrap_or_default();
    !NOT_FILENAMES.contains(&basename.as_str()) && FILE_EXTENSIONS.contains(&extension)
}

/// "src/cli.py:42" becomes "line 42 of cli dot py in src".
fn speak_file_refs(text: &str) -> String {
    let pattern = regex!(
        r"(?<!\w)((?:[\w.~-]*/)*)([A-Za-z0-9_-]+(?:\.[A-Za-z][\w-]*)+):(\d+)(?:-(\d+))?(?::(\d+))?(?!\w)"
    );
    replace(text, pattern, |captures: &Captures| {
        let start = group(captures, 3);
        let location = match (group(captures, 4), group(captures, 5)) {
            ("", "") => format!("line {start}"),
            ("", column) => format!("line {start}, column {column}"),
            (end, _) => format!("lines {start} to {end}"),
        };
        let spoken = format!("{location} of {}", speak_basename(group(captures, 2)));
        match speak_dirs(group(captures, 1)).as_str() {
            "" => spoken,
            directories => format!("{spoken} in {directories}"),
        }
    })
}

/// "docs/speech-rules.md" becomes "docs slash speech rules dot md".
fn speak_file_names(text: &str) -> String {
    let pattern =
        regex!(r"(?<![\w/~.-])((?:[\w.~-]*/)*)([A-Za-z0-9_-]+(?:\.[A-Za-z][\w-]*)+)(?![\w-])");
    replace(text, pattern, |captures: &Captures| {
        let basename = group(captures, 2);
        if !is_filename(basename) {
            return group(captures, 0).to_owned();
        }
        let spoken = speak_basename(basename);
        match speak_dirs(group(captures, 1)).as_str() {
            "" => spoken,
            directories => format!("{directories} slash {spoken}"),
        }
    })
}

fn strip_inline_markdown(line: &str) -> String {
    let rules: [(&Regex, &str); 10] = [
        (regex!(r"!\[[^\]]*\]\([^)]*\)"), ""),
        (regex!(r"\[([^\]]+)\]\([^)]*\)"), "${1}"),
        (regex!(r"\[([^\]]+)\]\[[^\]]*\]"), "${1}"),
        (regex!(r"`([^`]+)`"), "${1}"),
        (regex!(r"<!--.*?-->"), ""),
        (regex!(r"</?[a-zA-Z][^>]*>"), ""),
        (regex!(r"https?://\S+"), ""),
        (
            regex!(r"(?<![*\w])\*\*(?=\S)(.+?)(?<=\S)\*\*(?![*\w])"),
            "${1}",
        ),
        (regex!(r"(?<![*\w])\*(?=\S)(.+?)(?<=\S)\*(?![*\w])"), "${1}"),
        (regex!(r"(?<!~)~~(?=\S)(.+?)(?<=\S)~~(?!~)"), "${1}"),
    ];
    rules
        .into_iter()
        .fold(line.to_owned(), |line, (pattern, replacement)| {
            replace(&line, pattern, replacement)
        })
}

/// Headings and list items stand alone so each gets its own pause. Tables and fenced
/// code are dropped.
fn markdown_to_paragraphs(text: &str) -> Vec<String> {
    let text = replace(
        text,
        regex!(r"(?ms)^[ \t]*(```|~~~).*?^[ \t]*\1[ \t]*$"),
        "\n",
    );
    let text = replace(&text, regex!(r"```+|~~~+"), " ");

    let mut paragraphs: Vec<String> = Vec::new();
    let mut current: Vec<String> = Vec::new();
    let mut in_table = false;
    let flush = |current: &mut Vec<String>, paragraphs: &mut Vec<String>| {
        if !current.is_empty() {
            paragraphs.push(current.join(" "));
            current.clear();
        }
    };

    for raw in text.lines() {
        let row = raw.trim();
        if row.is_empty() {
            flush(&mut current, &mut paragraphs);
            in_table = false;
            continue;
        }
        let is_link_definition = matches(regex!(r"^\[[^\]]+\]:\s*\S"), row);
        let is_setext_underline = row.chars().all(|symbol| symbol == '=');
        if is_link_definition {
            flush(&mut current, &mut paragraphs);
            continue;
        }
        if matches(regex!(r"^\|?[\s:|-]*-[\s:|-]*\|?$"), row) {
            // Under a row of cells it starts a table; otherwise it's a horizontal rule.
            in_table = current.last().is_some_and(|line| line.contains('|'));
            if in_table {
                current.pop();
            }
            flush(&mut current, &mut paragraphs);
            continue;
        }
        if is_setext_underline {
            flush(&mut current, &mut paragraphs);
            continue;
        }
        let has_outer_pipes = row.len() >= 2 && row.starts_with('|') && row.ends_with('|');
        if has_outer_pipes || (in_table && row.contains('|')) {
            flush(&mut current, &mut paragraphs);
            continue;
        }
        in_table = false;
        if matches(regex!(r"^([-*_])(?:\s*\1){2,}$"), row) {
            flush(&mut current, &mut paragraphs);
            continue;
        }

        let item = regex!(r"^\s*([-*+]|\d+[.)])\s+");
        let is_item = matches(item, raw);
        let is_heading = matches(regex!(r"^\s{0,3}#{1,6}\s+"), raw);
        let unmarked = replace(raw, regex!(r"^\s{0,3}(#{1,6}\s*|(?:>\s?)+)"), "");
        let mut cleaned = replace(&strip_inline_markdown(&unmarked), item, "")
            .trim()
            .to_owned();
        if is_item {
            cleaned = replace(&cleaned, regex!(r"^\[[ xX]\]\s+"), "")
                .trim()
                .to_owned();
        }
        if is_heading || is_item || cleaned.is_empty() {
            flush(&mut current, &mut paragraphs);
            if !cleaned.is_empty() {
                paragraphs.push(cleaned);
            }
        } else {
            current.push(cleaned);
        }
    }
    flush(&mut current, &mut paragraphs);
    paragraphs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engineering_terms_are_spoken() {
        let actual = normalize("The AWS cli failed at src/engine.py:42, lmk", false);
        assert_eq!(
            actual,
            "The A.W.S. C L I failed at line 42 of engine dot py in src, let me know."
        );
    }

    #[test]
    fn versions_and_units_are_spoken() {
        let actual = normalize("Needs node >=1.2.3-rc.1, costs £1.63", false);
        assert_eq!(
            actual,
            "Needs node at least 1 point 2 point 3, rc 1, costs 1 point 6 3 pounds."
        );
    }

    #[test]
    fn markdown_is_reduced_to_prose() {
        let actual = normalize(
            "# Done\n- **one**\n- `two`\n\n```\ncode\n```\n| a | b |\n|---|---|\n| 1 | 2 |",
            true,
        );
        assert_eq!(actual, "Done.\none.\ntwo.");
    }
}
