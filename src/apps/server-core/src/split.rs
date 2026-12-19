//! 長い文章を発話の単位 (セグメント) に分ける。エンジンは 1 発話を丸ごと生成してから音を出し始めるので、
//! 短く分けるほど最初の音が早い。文の切れ目 (。！？と改行) で分け、短い文は `max_chars` までまとめる。
//! かぎ括弧や丸括弧の中では切らない (「本当？」と聞いた。は 1 文)。
//! 1 文が `max_chars` を超えるときは読点 (、,) で、それも無ければ文字数で切る。

const ENDERS: [char; 8] = ['。', '！', '？', '!', '?', '．', '\n', '…'];
/// 文末の記号の後ろに続いてよい閉じ記号 (文に含める)。
const CLOSERS: [char; 8] = ['」', '』', '）', ')', '】', '"', '”', '’'];

fn sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    let mut ended = false;
    let mut depth = 0usize; // 開いている括弧の数
    for c in text.chars() {
        if ended && !(ENDERS.contains(&c) || CLOSERS.contains(&c)) {
            out.push(std::mem::take(&mut current));
            ended = false;
        }
        if c == '\n' {
            ended = true; // 改行自体は文に入れない。閉じ忘れの括弧もここで打ち切る
            depth = 0;
            continue;
        }
        current.push(c);
        match c {
            '「' | '『' | '（' | '(' | '【' => depth += 1,
            '」' | '』' | '）' | ')' | '】' => depth = depth.saturating_sub(1),
            _ => {}
        }
        if ENDERS.contains(&c) && depth == 0 {
            ended = true;
        }
    }
    out.push(current);
    out.into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

fn hard_split(sentence: &str, max_chars: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    let mut count = 0;
    let mut last_comma = None; // current の中で、最後の読点の直後のバイト位置と文字数
    for c in sentence.chars() {
        current.push(c);
        count += 1;
        if matches!(c, '、' | ',' | '，') {
            last_comma = Some((current.len(), count));
        }
        if count >= max_chars {
            let (at, chars) = last_comma.unwrap_or((current.len(), count));
            let rest = current.split_off(at);
            out.push(std::mem::replace(&mut current, rest));
            count -= chars;
            last_comma = None;
        }
    }
    if !current.trim().is_empty() {
        out.push(current);
    }
    out
}

pub fn split(text: &str, max_chars: usize) -> Vec<String> {
    let max_chars = max_chars.max(1);
    let mut out: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut count = 0;
    for sentence in sentences(text) {
        let n = sentence.chars().count();
        if count > 0 && count + n > max_chars {
            out.push(std::mem::take(&mut current));
            count = 0;
        }
        if n > max_chars {
            out.extend(hard_split(&sentence, max_chars));
        } else {
            current.push_str(&sentence);
            count += n;
        }
    }
    if count > 0 {
        out.push(current);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::split;

    #[test]
    fn splits_at_sentence_ends_and_packs_short_ones() {
        assert_eq!(split("はい。", 40), ["はい。"]);
        assert_eq!(split("", 40), Vec::<String>::new());
        assert_eq!(split("  \n \n", 40), Vec::<String>::new());
        assert_eq!(split("はい。そうです。", 40), ["はい。そうです。"]);
        assert_eq!(split("はい。そうです。", 5), ["はい。", "そうです。"]);
        assert_eq!(
            split("「本当？」と聞いた。次の文。", 10),
            ["「本当？」と聞いた。", "次の文。"]
        );
        assert_eq!(split("え！？本当に。", 4), ["え！？", "本当に。"]);
        assert_eq!(split("一行目\n二行目", 4), ["一行目", "二行目"]);
    }

    #[test]
    fn long_sentence_is_cut_at_commas_then_by_length() {
        assert_eq!(
            split("あいう、えおかきく、けこ。", 6),
            ["あいう、", "えおかきく、", "けこ。"]
        );
        assert_eq!(
            split("あいうえおかきくけこ", 4),
            ["あいうえ", "おかきく", "けこ"]
        );
        let text = "今日は、とても良い天気ですね。少し遠くまで、散歩に行きませんか。";
        assert_eq!(split(text, 12).concat(), text);
    }
}
