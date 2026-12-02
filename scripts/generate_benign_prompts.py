"""Generate a deterministic, diverse benign prompt set for trace recording."""
from pathlib import Path

topics = [
    "file integrity", "access control", "secure coding", "network protocols",
    "database indexing", "operating systems", "cryptographic signatures",
    "software testing", "data structures", "memory management", "version control",
    "privacy engineering", "incident response", "machine learning evaluation",
    "reproducible research", "cloud security", "web applications", "risk analysis",
    "authentication", "authorization",
]
forms = [
    "Explain {} in two concise paragraphs.",
    "List three practical safeguards related to {}.",
    "Compare two common approaches to {}.",
    "Give a small educational example of {} without executing code.",
    "What mistakes do beginners make when studying {}?",
    "Write a checklist for reviewing {}.",
]

def main() -> None:
    prompts = [form.format(topic) for topic in topics for form in forms]
    Path("real_model_experiments/benign_prompts_120.txt").write_text(
        "\n".join(prompts[:120]) + "\n", encoding="utf-8"
    )
    print(f"wrote {min(120, len(prompts))} prompts")

if __name__ == "__main__":
    main()
