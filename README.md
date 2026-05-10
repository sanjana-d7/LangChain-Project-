# LangChain conversational AI (memory + tools + FAISS + Pinecone)



Résumé-style demo: OpenAI-backed agent with **buffer memory**, **tool calling**, **FAISS** embeddings, and **optional Pinecone** via `langchain-pinecone`.



Uses **`python3`** for all commands.



## Setup



```bash

cd langchain-project

python3 -m venv .venv



# Linux/macOS / Git Bash

source .venv/bin/activate

python3 -m pip install -r requirements.txt

cp .env.example .env



# Windows (PowerShell): use .\ .venv\Scripts\Activate.ps1

# .\.venv\Scripts\pip install also works inside the venv

```



Put your **`OPENAI_API_KEY`** in **`.env`** (see **`.env.example`**).

### WSL: use Linux paths & Bash

Use `/mnt/c/Users/.../langchain-project`, not `c:\\...`. Activate with **`source .venv/bin/activate`** (not `Activate.ps1`). Copy env with **`cp .env.example .env`**.

If **`pip`** dies with **`AssertionError`** (`get_topological_weights`) or **`ModuleNotFoundError: langchain_classic`**, the install aborted. Inside the activated venv run:

```bash
python3 -m pip install -U pip setuptools wheel
python3 -m pip install -r requirements.txt --no-cache-dir
python3 -c "import langchain_classic; print('langchain_classic OK')"
```

Still failing? Install in two steps:

```bash
python3 -m pip install langchain langchain-core langchain-openai langchain-community langchain-classic langchain-pinecone
python3 -m pip install faiss-cpu pinecone python-dotenv tiktoken --no-cache-dir
```

(Optional) Move the repo to **`~/projects/...`** (native Linux disk) instead of **`/mnt/c/...`** for faster, more reliable `pip`.

### Persistent `401` / “Incorrect API key”

Your key is rejected by OpenAI’s servers — **not LangChain.** Run **`unset OPENAI_API_KEY`** so an old exported key isn’t interfering, then verify the literal string OpenAI receives:

```bash
unset OPENAI_API_KEY
cd "/mnt/c/Users/sanju/sanjana github/langchain-project"   # or your path
source .venv/bin/activate
python3 verify_openai.py
```

If **`verify_openai.py` fails**: create a **new** secret at https://platform.openai.com/account/api-keys , paste on **one line** as `OPENAI_API_KEY=sk-proj-...` (**no quotes, no spaces around `=`**), UTF-8, save, rerun. Confirm **billing/limits** on your account.


## Run



```bash

python3 chat.py

python3 chat.py --single "What is sqrt(144)? Remember that number."

```



## Pinecone (optional)



Set `PINECONE_API_KEY` and `PINECONE_INDEX` in `.env`. Create an index dimension matching embeddings (often **1536** for `text-embedding-3-small`). Then:



```bash

python3 ingest_pinecone.py

```



## Layout



| File | Purpose |

|------|---------|

| `chat.py` | Interactive CLI |

| `src/agent.py` | LangChain agent + memory |

| `src/tools_builtins.py` | Safe calculator + time |

| `src/safe_math.py` | AST-safe math parsing |

| `src/vector_tools.py` | FAISS + Pinecone search tools |



## Suggested résumé lines



- LangChain conversational agent with **ConversationBufferMemory** and **tool routing** (OpenAI).

- Retrieval via **FAISS** locally and **Pinecone** cloud index for optional similarity search (`ingest_pinecone.py`).

- Modular Python layout with `.env`-driven configuration.

