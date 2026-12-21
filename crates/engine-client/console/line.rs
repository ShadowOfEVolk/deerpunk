use std::{borrow::Cow, collections::VecDeque, ops::Range};

const MAX_BYTES: usize = 4096;
const MAX_UNDO: usize = 64;

/// A single console input line. Both selection endpoints are UTF-8 byte boundaries.
#[derive(Default)]
pub(super) struct Line {
    text: String,
    caret: usize,
    anchor: usize,
    undo: VecDeque<Edit>,
    redo: Vec<Edit>,
    typing: bool,
}

// Only the replaced span is saved. Swapping it with the live span reverses the edit.
struct Edit {
    start: usize,
    len: usize,
    text: String,
    before: (usize, usize),
}

impl Edit {
    fn swap(&mut self, line: &mut String) {
        let range = self.start..self.start + self.len;
        let old = line[range.clone()].to_owned();
        line.replace_range(range, &self.text);
        self.len = self.text.len();
        self.text = old;
    }
}

impl Line {
    pub(super) fn text(&self) -> &str {
        &self.text
    }

    pub(super) fn caret(&self) -> usize {
        self.caret
    }

    pub(super) fn anchor(&self) -> usize {
        self.anchor
    }

    pub(super) fn selected(&self) -> &str {
        &self.text[self.selection()]
    }

    pub(super) fn reset(&mut self, text: &str) {
        match single_line(text, MAX_BYTES) {
            Cow::Borrowed(text) => {
                self.text.clear();
                self.text.push_str(text);
            }
            Cow::Owned(text) => self.text = text,
        }
        self.set_caret(self.text.len(), false);
        self.undo.clear();
        self.redo.clear();
    }

    pub(super) fn insert(&mut self, text: &str) {
        self.write_selection(text, true);
    }

    pub(super) fn paste(&mut self, text: &str) {
        self.write_selection(text, false);
    }

    pub(super) fn replace(&mut self, text: &str) {
        self.edit(0..self.text.len(), &single_line(text, MAX_BYTES), false);
    }

    pub(super) fn select_all(&mut self) {
        self.anchor = 0;
        self.set_caret(self.text.len(), true);
    }

    pub(super) fn select_word(&mut self, byte: usize) {
        self.typing = false;
        let mut byte = char_boundary(&self.text, byte);
        if byte == self.text.len() {
            byte = self.text.char_indices().next_back().map_or(0, |(i, _)| i);
        }
        let mut right = self.text[byte..].chars();
        let Some(ch) = right.next() else {
            return;
        };
        let class = word_class(ch);
        self.anchor = byte - run_len(self.text[..byte].chars().rev(), class);
        self.caret = byte + ch.len_utf8() + run_len(right, class);
    }

    pub(super) fn place(&mut self, byte: usize, extend: bool) {
        self.set_caret(char_boundary(&self.text, byte), extend);
    }

    pub(super) fn move_by(&mut self, forward: bool, word: bool, extend: bool) {
        let range = self.selection();
        let next = if !extend && !range.is_empty() {
            if forward {
                range.end
            } else {
                range.start
            }
        } else {
            self.step(forward, word)
        };
        self.set_caret(next, extend);
    }

    pub(super) fn delete(&mut self, forward: bool, word: bool) {
        let mut range = self.selection();
        if range.is_empty() {
            let next = self.step(forward, word);
            range = self.caret.min(next)..self.caret.max(next);
        }
        self.edit(range, "", false);
    }

    pub(super) fn undo(&mut self) {
        self.typing = false;
        if let Some(mut edit) = self.undo.pop_back() {
            edit.swap(&mut self.text);
            (self.caret, self.anchor) = edit.before;
            self.redo.push(edit);
        }
    }

    pub(super) fn redo(&mut self) {
        self.typing = false;
        if let Some(mut edit) = self.redo.pop() {
            edit.swap(&mut self.text);
            self.set_caret(edit.start + edit.len, false);
            self.undo.push_back(edit);
        }
    }

    fn selection(&self) -> Range<usize> {
        self.caret.min(self.anchor)..self.caret.max(self.anchor)
    }

    fn set_caret(&mut self, byte: usize, extend: bool) {
        self.typing = false;
        self.caret = byte;
        if !extend {
            self.anchor = byte;
        }
    }

    fn step(&self, forward: bool, word: bool) -> usize {
        if forward {
            self.caret + step_len(self.text[self.caret..].chars(), word)
        } else {
            self.caret - step_len(self.text[..self.caret].chars().rev(), word)
        }
    }

    fn write_selection(&mut self, text: &str, typing: bool) {
        let range = self.selection();
        let limit = MAX_BYTES - (self.text.len() - range.len());
        let text = single_line(text, limit);
        if text.is_empty() {
            self.typing &= typing;
            return;
        }
        self.edit(range, &text, typing);
    }

    fn edit(&mut self, range: Range<usize>, text: &str, typing: bool) {
        let end = range.start + text.len();
        if &self.text[range.clone()] == text {
            self.set_caret(end, false);
            return;
        }
        if typing && self.typing {
            self.undo.back_mut().expect("typing edit exists").len += text.len();
        } else {
            self.redo.clear();
            if self.undo.len() == MAX_UNDO {
                self.undo.pop_front();
            }
            self.undo.push_back(Edit {
                start: range.start,
                len: text.len(),
                text: self.text[range.clone()].to_owned(),
                before: (self.caret, self.anchor),
            });
        }
        self.text.replace_range(range, text);
        self.set_caret(end, false);
        self.typing = typing;
    }
}

fn char_boundary(text: &str, byte: usize) -> usize {
    let mut byte = byte.min(text.len());
    while !text.is_char_boundary(byte) {
        byte -= 1;
    }
    byte
}

fn single_line(text: &str, limit: usize) -> Cow<'_, str> {
    let first = text
        .char_indices()
        .take_while(|&(byte, _)| byte < limit)
        .find(|&(_, ch)| ch.is_control() || matches!(ch, '\u{2028}' | '\u{2029}'));
    let Some((first, _)) = first else {
        return Cow::Borrowed(&text[..char_boundary(text, limit)]);
    };
    let mut clean = Cow::Borrowed(&text[..first]);
    let mut rest = text[first..].chars().peekable();
    while clean.len() < limit {
        let Some(ch) = rest.next() else { break };
        let ch = match ch {
            '\r' => {
                rest.next_if_eq(&'\n');
                ' '
            }
            '\n' | '\t' | '\u{85}' | '\u{2028}' | '\u{2029}' => ' ',
            ch if ch.is_control() => continue,
            ch => ch,
        };
        if clean.len() + ch.len_utf8() > limit {
            break;
        }
        clean.to_mut().push(ch);
    }
    clean
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WordClass {
    Space,
    Word,
    Other,
}

fn word_class(ch: char) -> WordClass {
    if ch.is_whitespace() {
        WordClass::Space
    } else if ch.is_alphanumeric() || ch == '_' {
        WordClass::Word
    } else {
        WordClass::Other
    }
}

fn run_len(chars: impl Iterator<Item = char>, class: WordClass) -> usize {
    chars
        .take_while(|&ch| word_class(ch) == class)
        .map(char::len_utf8)
        .sum()
}

fn step_len(mut chars: impl Iterator<Item = char>, word: bool) -> usize {
    if !word {
        return chars.next().map_or(0, char::len_utf8);
    }
    let mut len = 0;
    for ch in chars.by_ref() {
        len += ch.len_utf8();
        let class = word_class(ch);
        if class != WordClass::Space {
            return len + run_len(chars, class);
        }
    }
    len
}
