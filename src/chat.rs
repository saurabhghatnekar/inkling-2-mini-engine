//! Tokenizer and Jinja2 chat template renderer for Inkling 2 Mini.
use anyhow::{anyhow, Result};
use minijinja::value::{Kwargs, Value};
use minijinja::{context, Environment, Error, ErrorKind};
use std::path::Path;
use tokenizers::Tokenizer;

pub const EOS_TOKEN: u32 = 200_006;
#[allow(dead_code)]
pub const END_MESSAGE_TOKEN: u32 = 200_010;
#[allow(dead_code)]
pub const CONTENT_THINKING_TOKEN: u32 = 200_008;
#[allow(dead_code)]
pub const CONTENT_TEXT_TOKEN: u32 = 200_004;
#[allow(dead_code)]
pub const MESSAGE_MODEL_TOKEN: u32 = 200_001;

const CUT: char = '\u{FDD0}';

pub struct Chat {
    pub tokenizer: Tokenizer,
    template: String,
    control: Vec<String>,
}

fn defuse_text(s: &str, control: &[String]) -> Option<String> {
    if !s.contains('<') && !s.contains(CUT) {
        return None;
    }
    let mut t = s.replace(CUT, "");
    if t.contains("<|") {
        for c in control {
            if t.contains(c.as_str()) {
                t = t.replace(c.as_str(), &format!("<{CUT}{}", &c[1..]));
            }
        }
    }
    let longest = control.iter().map(|c| c.len()).max().unwrap_or(0);
    let tail: Vec<usize> = t
        .char_indices()
        .rev()
        .take_while(|&(i, _)| t.len() - i < longest)
        .filter(|&(_, ch)| ch == '<')
        .map(|(i, _)| i)
        .collect();
    for i in tail {
        if control
            .iter()
            .any(|c| c.len() > t.len() - i && c.starts_with(&t[i..]))
        {
            t.insert(i + 1, CUT);
        }
    }
    (t != s).then_some(t)
}

fn defuse(v: &mut serde_json::Value, control: &[String]) {
    use serde_json::Value as J;
    match v {
        J::String(s) => {
            if let Some(t) = defuse_text(s, control) {
                *s = t;
            }
        }
        J::Array(a) => a.iter_mut().for_each(|x| defuse(x, control)),
        J::Object(m) => {
            if m.keys().any(|k| defuse_text(k, control).is_some()) {
                *m = std::mem::take(m)
                    .into_iter()
                    .map(|(k, x)| (defuse_text(&k, control).unwrap_or(k), x))
                    .collect();
            }
            m.values_mut().for_each(|x| defuse(x, control));
        }
        _ => {}
    }
}

fn write_json(
    v: &serde_json::Value,
    item: &str,
    key: &str,
    indent: Option<usize>,
    sort: bool,
    depth: usize,
    out: &mut String,
) {
    use serde_json::Value as J;
    let nl = |out: &mut String, d: usize| {
        if let Some(n) = indent {
            out.push('\n');
            out.push_str(&" ".repeat(n * d));
        }
    };
    let item = if indent.is_some() { item.trim_end() } else { item };
    match v {
        J::Array(a) if !a.is_empty() => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(item);
                }
                nl(out, depth + 1);
                write_json(x, item, key, indent, sort, depth + 1, out);
            }
            nl(out, depth);
            out.push(']');
        }
        J::Object(m) if !m.is_empty() => {
            out.push('{');
            let mut entries: Vec<(&String, &J)> = m.iter().collect();
            if sort {
                entries.sort_by(|a, b| a.0.cmp(b.0));
            }
            for (i, (k, x)) in entries.into_iter().enumerate() {
                if i > 0 {
                    out.push_str(item);
                }
                nl(out, depth + 1);
                out.push_str(&serde_json::to_string(k).unwrap());
                out.push_str(key);
                write_json(x, item, key, indent, sort, depth + 1, out);
            }
            nl(out, depth);
            out.push('}');
        }
        other => out.push_str(&other.to_string()),
    }
}

impl Chat {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))
            .map_err(|e| anyhow!("tokenizer.json: {e}"))?;
        let mut template = std::fs::read_to_string(model_dir.join("chat_template.jinja"))?;
        for tag in [
            "{%- generation -%}",
            "{%- endgeneration -%}",
            "{% generation %}",
            "{% endgeneration %}",
        ] {
            template = template.replace(tag, "");
        }
        let control: Vec<String> = tokenizer
            .get_added_tokens_decoder()
            .into_values()
            .map(|t| t.content)
            .collect();
        Ok(Self { tokenizer, template, control })
    }

    pub fn canonicalize(messages: &serde_json::Value) -> serde_json::Value {
        let mut m = messages.clone();
        for msg in m.as_array_mut().into_iter().flatten() {
            if msg.get("role").and_then(|r| r.as_str()) == Some("developer") {
                msg["role"] = "system".into();
            }
            for call in msg
                .get_mut("tool_calls")
                .and_then(|c| c.as_array_mut())
                .into_iter()
                .flatten()
            {
                if let Some(args) = call.pointer_mut("/function/arguments") {
                    if let Some(parsed) = args
                        .as_str()
                        .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok())
                    {
                        *args = parsed;
                    }
                }
            }
        }
        m
    }

    pub fn render(
        &self,
        messages: &serde_json::Value,
        tools: Option<&serde_json::Value>,
        reasoning_effort: Option<&serde_json::Value>,
    ) -> Result<String> {
        let mut env = Environment::new();
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", |msg: String| -> Result<String, Error> {
            Err(Error::new(ErrorKind::InvalidOperation, msg))
        });
        env.add_filter("tojson", |v: Value, kw: Kwargs| -> Result<Value, Error> {
            let sort = kw.get::<Option<bool>>("sort_keys")?.unwrap_or(false);
            let seps: Option<Vec<String>> = kw.get("separators")?;
            let indent: Option<usize> = kw.get("indent")?;
            kw.assert_all_used()?;
            let j = serde_json::to_value(&v)
                .map_err(|e| Error::new(ErrorKind::InvalidOperation, e.to_string()))?;
            let (item, key) = match &seps {
                Some(s) if s.len() == 2 => (s[0].clone(), s[1].clone()),
                _ => (", ".to_string(), ": ".to_string()),
            };
            let mut out = String::new();
            write_json(&j, &item, &key, indent, sort, 0, &mut out);
            Ok(Value::from_safe_string(out))
        });
        env.add_template("chat", &self.template)?;
        let mut messages = Self::canonicalize(messages);
        let mut tools = tools.cloned();
        let mut effort = reasoning_effort.cloned();
        defuse(&mut messages, &self.control);
        tools.iter_mut().chain(effort.iter_mut()).for_each(|v| defuse(v, &self.control));
        let out = env.get_template("chat")?.render(context! {
            messages => messages,
            tools => tools,
            reasoning_effort => effort,
            add_generation_prompt => true,
        })?;
        Ok(out)
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        for piece in text.split(CUT).filter(|p| !p.is_empty()) {
            ids.extend_from_slice(
                self.tokenizer
                    .encode(piece, false)
                    .map_err(|e| anyhow!("encode: {e}"))?
                    .get_ids(),
            );
        }
        Ok(ids)
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.tokenizer
            .decode(ids, false)
            .map_err(|e| anyhow!("decode: {e}"))
    }
}
