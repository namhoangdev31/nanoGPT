use serde::Deserialize;
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Clone)]
pub struct RagChunk {
    pub path: String,
    pub start_line: usize,
    pub end_line: usize,
    pub content: String,
}

pub struct LocalRagIndex {
    chunks: Vec<RagChunk>,
}

impl LocalRagIndex {
    pub fn build(root: &Path) -> Self {
        let mut files = Vec::new();
        collect_source_files(root, &mut files, 0);
        let mut chunks = Vec::new();

        for path in files.into_iter().take(200) {
            if let Ok(text) = fs::read_to_string(&path) {
                let rel = path
                    .strip_prefix(root)
                    .unwrap_or(&path)
                    .to_string_lossy()
                    .to_string();
                let lines: Vec<&str> = text.lines().collect();
                let mut i = 0;
                while i < lines.len() {
                    let end = (i + 20).min(lines.len());
                    let snippet = lines[i..end].join("\n");
                    if !snippet.trim().is_empty() {
                        chunks.push(RagChunk {
                            path: rel.clone(),
                            start_line: i + 1,
                            end_line: end,
                            content: snippet,
                        });
                    }
                    if end == lines.len() {
                        break;
                    }
                    i += 15;
                }
            }
        }

        Self { chunks }
    }

    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    pub fn search(&self, query: &str, top_k: usize) -> Vec<&RagChunk> {
        let tokens: HashSet<String> = query
            .to_lowercase()
            .split(|c: char| !c.is_alphanumeric() && c != '_')
            .filter(|s| s.len() >= 2)
            .map(|s| s.to_string())
            .collect();

        if tokens.is_empty() {
            return Vec::new();
        }

        let mut scored: Vec<(usize, &RagChunk)> = self
            .chunks
            .iter()
            .filter_map(|chunk| {
                let lower = chunk.content.to_lowercase();
                let path_lower = chunk.path.to_lowercase();
                let mut score = 0usize;
                for tok in &tokens {
                    if path_lower.contains(tok.as_str()) {
                        score += 5;
                    }
                    let count = lower.matches(tok.as_str()).count();
                    score += count.min(4);
                }
                if score > 0 {
                    Some((score, chunk))
                } else {
                    None
                }
            })
            .collect();

        scored.sort_by(|a, b| b.0.cmp(&a.0));
        scored.into_iter().take(top_k).map(|(_, c)| c).collect()
    }
}

fn collect_source_files(dir: &Path, out: &mut Vec<PathBuf>, depth: usize) {
    if depth > 4 || out.len() >= 200 {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if name.starts_with('.')
            || matches!(
                name,
                "target" | "vendor" | "node_modules" | "out-ev" | "data" | "pretrained"
            )
        {
            continue;
        }
        if path.is_dir() {
            collect_source_files(&path, out, depth + 1);
        } else if path.is_file() {
            let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");
            if matches!(
                ext,
                "rs" | "py" | "ts" | "js" | "go" | "c" | "cpp" | "toml" | "md" | "yml" | "yaml"
            ) {
                if let Ok(meta) = fs::metadata(&path) {
                    if meta.len() <= 200_000 {
                        out.push(path);
                    }
                }
            }
        }
    }
}

#[derive(Deserialize)]
struct ToolCall {
    name: String,
    #[serde(default)]
    args: serde_json::Value,
}

pub fn extract_tool_call(text: &str) -> Option<(String, String)> {
    if let (Some(s), Some(e)) = (text.find("<tool_call>"), text.find("</tool_call>")) {
        if s < e {
            let raw_json = text[s + "<tool_call>".len()..e].trim();
            if let Ok(parsed) = serde_json::from_str::<ToolCall>(raw_json) {
                let result = execute_tool(&parsed.name, &parsed.args);
                return Some((parsed.name, result));
            }
        }
    }
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("TOOL:") {
            let parts: Vec<&str> = rest.trim().splitn(2, ' ').collect();
            let name = parts[0].trim();
            let arg = parts.get(1).map(|s| s.trim()).unwrap_or("");
            let args = match name {
                "read_file" => serde_json::json!({ "path": arg, "start_line": 1, "end_line": 120 }),
                "search_code" => serde_json::json!({ "pattern": arg, "path": "src" }),
                "list_files" => serde_json::json!({ "dir": if arg.is_empty() { "." } else { arg } }),
                "run_check" => serde_json::json!({ "cmd": arg }),
                _ => continue,
            };
            let result = execute_tool(name, &args);
            return Some((name.to_string(), result));
        }
    }
    None
}

pub fn execute_tool(name: &str, args: &serde_json::Value) -> String {
    match name {
        "read_file" => {
            let path = args.get("path").and_then(|v| v.as_str()).unwrap_or("");
            let start = args.get("start_line").and_then(|v| v.as_u64()).unwrap_or(1) as usize;
            let end = args.get("end_line").and_then(|v| v.as_u64()).unwrap_or(120) as usize;
            tool_read_file(path, start, end)
        }
        "search_code" => {
            let pattern = args.get("pattern").and_then(|v| v.as_str()).unwrap_or("");
            let path = args.get("path").and_then(|v| v.as_str()).unwrap_or("src");
            tool_search_code(pattern, path)
        }
        "list_files" => {
            let dir = args.get("dir").and_then(|v| v.as_str()).unwrap_or(".");
            tool_list_files(dir)
        }
        "run_check" => {
            let cmd = args.get("cmd").and_then(|v| v.as_str()).unwrap_or("");
            tool_run_check(cmd)
        }
        _ => format!("Unknown tool '{}'. Available: read_file, search_code, list_files, run_check", name),
    }
}

fn tool_read_file(path: &str, start_line: usize, end_line: usize) -> String {
    if path.is_empty() || path.contains("..") {
        return "Invalid file path.".to_string();
    }
    match fs::read_to_string(path) {
        Ok(content) => {
            let lines: Vec<&str> = content.lines().collect();
            let s = start_line.saturating_sub(1).min(lines.len());
            let e = end_line.min(lines.len()).max(s);
            let mut out = format!("File {} (lines {}-{} of {}):\n", path, s + 1, e, lines.len());
            for (idx, line) in lines[s..e].iter().enumerate() {
                out.push_str(&format!("{}: {}\n", s + idx + 1, line));
            }
            truncate_output(out, 3000)
        }
        Err(e) => format!("Failed to read {}: {}", path, e),
    }
}

fn tool_search_code(pattern: &str, path: &str) -> String {
    if pattern.is_empty() {
        return "Empty search pattern.".to_string();
    }
    let out = Command::new("rg")
        .args(["-n", "--max-count", "20", "--glob", "!target", "--glob", "!vendor", pattern, path])
        .output()
        .or_else(|_| Command::new("grep").args(["-rn", "-m", "20", pattern, path]).output());

    match out {
        Ok(res) => {
            let stdout = String::from_utf8_lossy(&res.stdout).to_string();
            if stdout.trim().is_empty() {
                format!("No matches found for '{}' in '{}'", pattern, path)
            } else {
                truncate_output(stdout, 3000)
            }
        }
        Err(e) => format!("Search error: {}", e),
    }
}

fn tool_list_files(dir: &str) -> String {
    if dir.contains("..") {
        return "Invalid directory.".to_string();
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return format!("Cannot list directory '{}'", dir);
    };
    let mut items: Vec<String> = entries
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().to_string();
            if name.starts_with('.') || name == "target" || name == "vendor" {
                return None;
            }
            let suffix = if e.path().is_dir() { "/" } else { "" };
            Some(format!("{}{}", name, suffix))
        })
        .collect();
    items.sort();
    items.join("\n")
}

fn tool_run_check(cmd: &str) -> String {
    let trimmed = cmd.trim();
    let allowed = [
        "cargo check",
        "cargo test",
        "cargo clippy",
        "git status",
        "git diff --stat",
        "ls",
        "pwd",
    ];
    if !allowed.iter().any(|prefix| trimmed.starts_with(prefix)) {
        return format!(
            "Blocked command '{}'. Allowed prefixes: {:?}",
            trimmed, allowed
        );
    }
    match Command::new("sh").args(["-c", trimmed]).output() {
        Ok(out) => {
            let mut combined = String::new();
            combined.push_str(&String::from_utf8_lossy(&out.stdout));
            combined.push_str(&String::from_utf8_lossy(&out.stderr));
            truncate_output(combined, 3000)
        }
        Err(e) => format!("Failed to run '{}': {}", trimmed, e),
    }
}

fn truncate_output(mut s: String, max_chars: usize) -> String {
    if s.len() > max_chars {
        s.truncate(max_chars);
        s.push_str("\n...[truncated]");
    }
    s
}
