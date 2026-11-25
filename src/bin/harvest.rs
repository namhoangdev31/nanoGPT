use anyhow::{Context, Result};
use clap::Parser;
use ev::EVTokenizer;
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread;
use std::time::Duration;

#[derive(Parser, Debug)]
#[command(author, version, about = "E.V. 24/7 Multi-Language GitHub & arXiv Harvester")]
struct HarvesterArgs {
    /// Destination directory for streamed token bins
    #[arg(long, default_value = "data/stream")]
    stream_dir: PathBuf,

    /// Raw text storage directory
    #[arg(long, default_value = "data/raw")]
    raw_dir: PathBuf,

    /// Interval between scraping rounds in seconds
    #[arg(long, default_value_t = 45)]
    interval_secs: u64,

    /// Run continuously 24/7
    #[arg(long)]
    continuous: bool,
}

#[derive(Deserialize)]
struct GhSearchResp {
    items: Option<Vec<GhRepo>>,
}

#[derive(Deserialize, Clone)]
struct GhRepo {
    full_name: String,
    default_branch: String,
}

#[derive(Deserialize)]
struct GhTreeResp {
    tree: Option<Vec<GhTreeItem>>,
}

#[derive(Deserialize)]
struct GhTreeItem {
    path: String,
    #[serde(rename = "type")]
    item_type: String,
    size: Option<u64>,
}

struct LangSpec {
    api_name: &'static str,
    fence: &'static str,
    bucket: &'static str,
    extensions: &'static [&'static str],
}

const LANGUAGES: &[LangSpec] = &[
    LangSpec { api_name: "rust", fence: "rust", bucket: "rust", extensions: &[".rs"] },
    LangSpec { api_name: "python", fence: "python", bucket: "python", extensions: &[".py"] },
    LangSpec { api_name: "typescript", fence: "typescript", bucket: "web", extensions: &[".ts", ".tsx"] },
    LangSpec { api_name: "javascript", fence: "javascript", bucket: "web", extensions: &[".js", ".mjs"] },
    LangSpec { api_name: "go", fence: "go", bucket: "web", extensions: &[".go"] },
    LangSpec { api_name: "cpp", fence: "cpp", bucket: "web", extensions: &[".cpp", ".hpp", ".cc"] },
    LangSpec { api_name: "c", fence: "c", bucket: "web", extensions: &[".c", ".h"] },
    LangSpec { api_name: "java", fence: "java", bucket: "web", extensions: &[".java"] },
    LangSpec { api_name: "shell", fence: "bash", bucket: "web", extensions: &[".sh"] },
    LangSpec { api_name: "kotlin", fence: "kotlin", bucket: "web", extensions: &[".kt"] },
];

const FALLBACK_SOURCES: &[(&str, &str, &str)] = &[
    ("tokio-rs/tokio", "tokio/src/sync/mpsc/mod.rs", "rust"),
    ("hyperium/hyper", "src/client/conn/http1.rs", "rust"),
    ("clap-rs/clap", "clap_builder/src/parser/parser.rs", "rust"),
    ("serde-rs/serde", "serde/src/de/mod.rs", "rust"),
    ("fastapi/fastapi", "fastapi/routing.py", "python"),
    ("pallets/flask", "src/flask/app.py", "python"),
    ("pytorch/pytorch", "torch/nn/modules/linear.py", "python"),
    ("microsoft/TypeScript", "src/compiler/scanner.ts", "typescript"),
    ("gin-gonic/gin", "gin.go", "go"),
    ("golang/go", "src/net/http/server.go", "go"),
    ("nlohmann/json", "include/nlohmann/json.hpp", "cpp"),
    ("redis/redis", "src/dict.c", "c"),
    ("spring-projects/spring-boot", "spring-boot-project/spring-boot/src/main/java/org/springframework/boot/SpringApplication.java", "java"),
];

fn curl_get(url: &str) -> Result<String> {
    let output = Command::new("curl")
        .args(["-sL", "--max-time", "15", "-A", "nanoX-EV-Harvester/1.0", url])
        .output()
        .with_context(|| format!("curl failed for {}", url))?;
    if !output.status.success() {
        return Ok(String::new());
    }
    Ok(String::from_utf8_lossy(&output.stdout).to_string())
}

fn fetch_arxiv(category: &str, max_results: usize, start: usize) -> Result<String> {
    let url = format!(
        "https://export.arxiv.org/api/query?search_query=cat:{}&start={}&max_results={}",
        category, start, max_results
    );
    let xml = curl_get(&url)?;
    if xml.is_empty() {
        return Ok(String::new());
    }

    let mut collected = String::new();
    for entry in xml.split("<entry>") {
        if !entry.contains("</entry>") {
            continue;
        }
        let title = extract_tag(entry, "title").unwrap_or_default();
        let summary = extract_tag(entry, "summary").unwrap_or_default();

        if !title.is_empty() && !summary.is_empty() {
            let clean_title = title.replace('\n', " ").trim().to_string();
            let clean_summary = summary.replace('\n', " ").trim().to_string();
            collected.push_str(&format!(
                "<bos><start_of_turn>user\nExplain the academic paper and core contribution of: {}<end_of_turn>\n<start_of_turn>model\n{}<end_of_turn>\n\n",
                clean_title, clean_summary
            ));
        }
    }
    Ok(collected)
}

fn extract_tag<'a>(xml: &'a str, tag: &str) -> Option<&'a str> {
    let start_tag = format!("<{}>", tag);
    let end_tag = format!("</{}>", tag);
    let start = xml.find(&start_tag)? + start_tag.len();
    let end = xml[start..].find(&end_tag)? + start;
    Some(&xml[start..end])
}

fn fetch_raw_github(repo: &str, branch: &str, file_path: &str) -> Result<String> {
    let url = format!(
        "https://raw.githubusercontent.com/{}/{}/{}",
        repo, branch, file_path
    );
    let code = curl_get(&url)?;
    if code.len() < 100 || code.contains("404: Not Found") {
        return Ok(String::new());
    }
    Ok(code)
}

fn format_code_sample(repo: &str, file_path: &str, fence: &str, code: &str) -> String {
    let trimmed = if code.len() > 20_000 {
        &code[..20_000]
    } else {
        code
    };
    format!(
        "<bos><start_of_turn>user\nAnalyze and show production {} code from {}/{}:\n<end_of_turn>\n<start_of_turn>model\n```{}\n{}\n```<end_of_turn>\n\n",
        fence, repo, file_path, fence, trimmed.trim()
    )
}

struct GitHubHarvester {
    repo_cache: HashMap<String, Vec<GhRepo>>,
    file_cache: HashMap<String, Vec<String>>,
    seen_files: HashSet<String>,
    repo_cursor: HashMap<String, usize>,
}

impl GitHubHarvester {
    fn new() -> Self {
        Self {
            repo_cache: HashMap::new(),
            file_cache: HashMap::new(),
            seen_files: HashSet::new(),
            repo_cursor: HashMap::new(),
        }
    }

    fn ensure_repos(&mut self, lang: &LangSpec) -> Vec<GhRepo> {
        if let Some(cached) = self.repo_cache.get(lang.api_name) {
            if !cached.is_empty() {
                return cached.clone();
            }
        }
        let url = format!(
            "https://api.github.com/search/repositories?q=language:{}+stars:>2000&sort=stars&order=desc&per_page=30",
            lang.api_name
        );
        if let Ok(body) = curl_get(&url) {
            if let Ok(parsed) = serde_json::from_str::<GhSearchResp>(&body) {
                if let Some(items) = parsed.items {
                    if !items.is_empty() {
                        self.repo_cache.insert(lang.api_name.to_string(), items.clone());
                        return items;
                    }
                }
            }
        }
        Vec::new()
    }

    fn ensure_files(&mut self, repo: &GhRepo, extensions: &[&str]) -> Vec<String> {
        if let Some(cached) = self.file_cache.get(&repo.full_name) {
            return cached.clone();
        }
        let url = format!(
            "https://api.github.com/repos/{}/git/trees/{}?recursive=1",
            repo.full_name, repo.default_branch
        );
        if let Ok(body) = curl_get(&url) {
            if let Ok(parsed) = serde_json::from_str::<GhTreeResp>(&body) {
                if let Some(tree) = parsed.tree {
                    let files: Vec<String> = tree
                        .into_iter()
                        .filter(|item| {
                            item.item_type == "blob"
                                && item.size.unwrap_or(0) >= 500
                                && item.size.unwrap_or(0) <= 25_000
                                && !item.path.contains("test")
                                && !item.path.contains("vendor/")
                                && !item.path.contains("node_modules/")
                                && !item.path.contains(".min.")
                                && extensions.iter().any(|ext| item.path.ends_with(ext))
                        })
                        .map(|item| item.path)
                        .collect();
                    self.file_cache.insert(repo.full_name.clone(), files.clone());
                    return files;
                }
            }
        }
        Vec::new()
    }

    fn harvest_language(&mut self, lang: &LangSpec, max_files: usize, round: usize) -> String {
        let repos = self.ensure_repos(lang);
        let mut batch = String::new();
        let mut fetched = 0;

        if !repos.is_empty() {
            let start_idx = *self.repo_cursor.get(lang.api_name).unwrap_or(&0);
            for offset in 0..repos.len().min(3) {
                let repo = &repos[(start_idx + offset) % repos.len()];
                let files = self.ensure_files(repo, lang.extensions);
                for path in files {
                    let key = format!("{}/{}", repo.full_name, path);
                    if self.seen_files.contains(&key) {
                        continue;
                    }
                    self.seen_files.insert(key);
                    if let Ok(code) = fetch_raw_github(&repo.full_name, &repo.default_branch, &path) {
                        if !code.is_empty() {
                            println!("       [+] [{}] {}/{} ({} bytes)", lang.fence, repo.full_name, path, code.len());
                            batch.push_str(&format_code_sample(&repo.full_name, &path, lang.fence, &code));
                            fetched += 1;
                            if fetched >= max_files {
                                self.repo_cursor.insert(lang.api_name.to_string(), (start_idx + offset + 1) % repos.len());
                                return batch;
                            }
                        }
                    }
                }
            }
            self.repo_cursor.insert(lang.api_name.to_string(), (start_idx + 1) % repos.len());
        }

        // Fallback if GitHub API hits unauthenticated rate limit
        if fetched == 0 {
            let (repo, path, fence) = FALLBACK_SOURCES[(round - 1) % FALLBACK_SOURCES.len()];
            for branch in ["main", "master"] {
                if let Ok(code) = fetch_raw_github(repo, branch, path) {
                    if !code.is_empty() {
                        println!("       [+] [fallback:{}] {}/{} ({} bytes)", fence, repo, path, code.len());
                        batch.push_str(&format_code_sample(repo, path, fence, &code));
                        break;
                    }
                }
            }
        }
        batch
    }
}

fn append_tokens(path: &Path, tokens: &[u32]) -> Result<()> {
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    let mut bytes = Vec::with_capacity(tokens.len() * 4);
    for &tok in tokens {
        bytes.extend_from_slice(&tok.to_le_bytes());
    }
    file.write_all(&bytes)?;
    Ok(())
}

fn main() -> Result<()> {
    let args = HarvesterArgs::parse();
    fs::create_dir_all(&args.stream_dir)?;
    fs::create_dir_all(&args.raw_dir)?;

    println!("=================================================================");
    println!("  Model E.V. — 24/7 Multi-Language GitHub & arXiv Harvester");
    println!("  Languages: Rust, Python, TS, JS, Go, C++, C, Java, Bash, Kotlin");
    println!("  Tokenizer: Gemma 3 (u32 LE stream)");
    println!("  Stream Output: {:?}", args.stream_dir);
    println!("=================================================================");

    let tokenizer = EVTokenizer::new()?;
    let stream_bin_path = args.stream_dir.join("stream.bin");
    let mut gh = GitHubHarvester::new();

    let arxiv_categories = [
        "cs.AI", "cs.CL", "cs.LG", "cs.SE", "cs.PL", "cs.DC", "cs.CR", "cs.DB", "cs.OS", "stat.ML",
    ];

    let mut round = 0;
    loop {
        round += 1;
        println!("\n[*] [Round {}] Đang thu thập dữ liệu học thuật & code đa ngôn ngữ...", round);
        let mut text_batch = String::new();

        let cat = arxiv_categories[(round - 1) % arxiv_categories.len()];
        let start_offset = ((round - 1) / arxiv_categories.len()) * 5;
        println!("    -> arXiv Category: \"{}\" (offset={})", cat, start_offset);
        match fetch_arxiv(cat, 5, start_offset) {
            Ok(content) if !content.is_empty() => {
                println!("       [+] Thu thập bài báo arXiv ({} bytes)", content.len());
                let acad_tokens = tokenizer.encode(&content);
                append_tokens(&args.stream_dir.join("academic.bin"), &acad_tokens)?;
                text_batch.push_str(&content);
            }
            Ok(_) => println!("       [-] Không có bài viết mới."),
            Err(e) => println!("       [!] Lỗi arXiv: {e}"),
        }

        let lang = &LANGUAGES[(round - 1) % LANGUAGES.len()];
        println!("    -> GitHub Multi-Language: {} (bucket: {})", lang.api_name, lang.bucket);
        let gh_content = gh.harvest_language(lang, 2, round);
        if !gh_content.is_empty() {
            let bucket_tokens = tokenizer.encode(&gh_content);
            append_tokens(&args.stream_dir.join(format!("{}.bin", lang.bucket)), &bucket_tokens)?;
            text_batch.push_str(&gh_content);
        }

        if !text_batch.is_empty() {
            let tokens = tokenizer.encode(&text_batch);
            append_tokens(&stream_bin_path, &tokens)?;
            let total_bytes = fs::metadata(&stream_bin_path)?.len();
            let total_tokens = total_bytes / 4;
            println!("    [⚡] Đã nén và bổ sung {} tokens mới vào {:?}", tokens.len(), stream_bin_path);
            println!("    [📊] Tổng kho tri thức stream hiện tại: {} tokens (~{:.2} KB)", total_tokens, total_bytes as f64 / 1024.0);
        }

        if !args.continuous {
            break;
        }

        println!("    [⏳] Tạm nghỉ {} giây trước chu kỳ tiếp theo...", args.interval_secs);
        thread::sleep(Duration::from_secs(args.interval_secs));
    }

    Ok(())
}
