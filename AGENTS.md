# AGENTS.md — RinKaname/aquila-135m-csqa

> Migrated from Google Jules memories for Google Antigravity.

## Workflow & Preferences

- Before making code changes, enter deep planning mode: ask clarifying questions to confirm assumptions and requirements (avoiding questions whose answers can be derived directly from the codebase). Create an execution plan only after requirements are clear; once approved, execute autonomously without asking for further confirmation unless blocked.

## Build, Run & Test

- The repository uses Python and depends on machine learning and Hugging Face ecosystem libraries, including torch, transformers, accelerate, and tiktoken.

## Architecture & Project Notes

- When instantiating tokenizers for Aquila/Qwen models using AutoTokenizer, apply a monkey-patch to PreTrainedTokenizer._update_total_vocab_size to bypass AttributeError: QWenTokenizer has no attribute mergeable_ranks.
- Do not ask clarifying questions if the answers can be derived directly from the codebase.
