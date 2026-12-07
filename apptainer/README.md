# Apptainer containers

TACK runs from container images, not from a venv. Three profiles, one per set
of `pyproject.toml` extras:

| Image | `uv sync` | Use it for |
|---|---|---|
| `inference.sif` | base + `--extra dev` | Loading a published ensemble and scoring molecules; notebooks. No torch — so **not** the test suite, whose fusion modules import torch, `datasets` and `statsmodels`. |
| `serve.sif` | `--extra serve` | `tack serve`, the HTTP surrogate server. Smallest image, and still torch-free. |
| `training.sif` | `--extra gp --extra training --extra dev` | `tack train` / `tack evaluate`, the torch-backed fusion surrogates, `tack_dataset/` curation. Needs a GPU for `.fit()`. |

Each is a single file whatever it contains, which is the point: a `uv sync` tree
is tens of thousands of small files and blows `$HOME` file-count quotas.

`.sif` files are not committed (`.gitignore` excludes `apptainer/*.sif`). Build
them per cluster — an image embeds absolute paths and wheels resolved for one
architecture.

## Before you build

The refreshed `uv.lock` resolves `tackai` 2.0.0 with the `gp`, `serve`,
`training` and `dev` profiles. Definitions install with `uv sync --frozen` and
never re-resolve during a build. The recorded numeric-library versions match
those used for the fast-model review candidate.

After changing `pyproject.toml`, refresh the lock explicitly, check it, and
review/commit that dependency change before building. A container can supply uv;
bind the checkout root read-write so uv can replace the lock atomically:

```bash
# From the checkout; keep caches outside $HOME.
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/../cache/uv}"
mkdir -p "$UV_CACHE_DIR"
env -u PYTHONPATH apptainer exec --bind "$PWD:/opt/repo" \
  --bind "$UV_CACHE_DIR:$UV_CACHE_DIR" --env UV_CACHE_DIR="$UV_CACHE_DIR" \
  --pwd /opt/repo apptainer/training.sif uv lock --python /opt/venv/bin/python
# Run `uv lock --check` through the same image/binds to validate the result.
```

RDKit descriptor lists can change between releases. New model bundles record
names/order and Morgan geometry; restore them with `ensemble.load_data()` rather
than deriving a layout from the current RDKit defaults. Check predictions after
any dependency change. Source edits alone do not require rebuilding an image.

**Relocate Apptainer's scratch directories.** The defaults under `$HOME` and
`/tmp` are too small or mounted `nodev`:

```bash
export APPTAINER_CACHEDIR=/proj/berzelius-2026-62/users/x_steri/TACKOS-top/cache/apptainer
export APPTAINER_TMPDIR=/proj/berzelius-2026-62/users/x_steri/TACKOS-top/cache/apptainer-tmp
```

**Build on the login node.** Builds need outbound internet (PyPI, the `uv`
installer) and compute nodes have none. Berzelius is uniformly `x86_64`, so the
login node is the right architecture; on a cluster where login and GPU nodes
differ (Arrhenius: `x86_64` login, `aarch64` GH200), build inside an allocation
on a node of the target architecture instead.

## Build

From the **repo root** — `%files` paths resolve against the build's working
directory, not the `.def`'s location:

```bash
apptainer build --ignore-fakeroot-command apptainer/inference.sif apptainer/inference.def
apptainer build --ignore-fakeroot-command apptainer/serve.sif     apptainer/serve.def
apptainer build --ignore-fakeroot-command apptainer/training.sif  apptainer/training.def   # slow: torch + Lightning + transformers
```

`--ignore-fakeroot-command` is required wherever the account has no
`/etc/subuid` entry (the Berzelius case); it is harmless elsewhere. If a
rootless build is impossible altogether, build where you have root and copy the
`.sif` over, or use `apptainer build --remote` after `apptainer remote login`.

Each build runs its `%def`'s `%test`, which imports the heavy packages and
checks the `tack` console script. **That is not proof the image works** — it
cannot see a missing cache table or a stale Hub artifact. Run the real entry
point against real input once before trusting a fresh image.

## Run

Two things are never baked in and must be passed every time:

- **`TACKAI_CACHE`** — the embedding cache (ESM protein, cell-line/assay
  sentence embeddings and their PCA reductions, Morgan FPs, RDKit descriptors).
  Bind it and point the variable at the mount. Unset, TACK falls back to
  `~/.cache/tackai/`, and `$HOME` is over quota. Never regenerate it casually:
  the surrogates need the embedding versions used at training time, and a
  mismatched protein embedding space gives `Feature shape mismatch` on every
  request for the server's life.
- **Secrets.** `.env` is a dotfile, so `bind_live_repo.sh` does not mount it and
  `load_dotenv()` finds nothing inside the container. Source it on the host
  (`set -a; source .env; set +a`) and forward what you need with `--env`. Every
  `ailab-bio/*` repo is private, so `HF_TOKEN` is needed for any Hub read; pass
  it nowhere but `huggingface.co`, and never echo the file.

`bind_live_repo.sh` mounts your live checkout over the image's build-time
snapshot, one `--bind` per top-level entry (skipping `.git/`, `.venv/`,
`__pycache__/`, `.worktrees/`, `cache/`, `.cache/`, `.pytest_cache/`). `tackai`
is installed editable, so what runs is whatever is on disk right now.

With `$CACHE` set to the host `TACKAI_CACHE` directory:

```bash
# Score molecules with a published ensemble
apptainer exec $(bash apptainer/bind_live_repo.sh) \
    --bind "$CACHE":/cache --env TACKAI_CACHE=/cache --env HF_TOKEN="$HF_TOKEN" \
    apptainer/inference.sif tack predict \
    --repo-id ailab-bio/TACK-ensembles --subfolder dmax_caruana \
    --input-csv compounds.csv --output-csv predictions.csv

# Host the surrogate server -- 127.0.0.1 only, there is NO AUTHENTICATION
apptainer exec $(bash apptainer/bind_live_repo.sh) \
    --bind "$CACHE":/cache --env TACKAI_CACHE=/cache --env HF_TOKEN="$HF_TOKEN" \
    apptainer/serve.sif tack serve --repo-id ailab-bio/TACK-Fast-Ensemble \
    --context reinvent/example_context.json --port 8777

# Train one config -- needs --nv AND a real GPU allocation
srun -A berzelius-2026-299 -p berzelius --gpus=1 --cpus-per-task=16 \
    apptainer exec --nv $(bash apptainer/bind_live_repo.sh) \
    --bind "$CACHE":/cache --env TACKAI_CACHE=/cache \
    apptainer/training.sif tack train model=xgboost data=fp task=dmax group=scaffold

# Tests -- the training profile, not inference: the fusion tests import torch,
# datasets and statsmodels. -p no:cacheprovider because .pytest_cache/ would
# land on the read-only image root (Errno 30) unless it exists on the host.
apptainer exec $(bash apptainer/bind_live_repo.sh) \
    --bind "$CACHE":/cache --env TACKAI_CACHE=/cache --pwd /opt/repo \
    apptainer/training.sif pytest -m "not requires_cache" -p no:cacheprovider

# Any plain script. `apptainer exec` execve()s its argument, so naming a .py
# directly gives a bare "FATAL: permission denied" unless the file is +x with a
# shebang -- name the interpreter, and use --pwd so the relative path resolves
# against the bind-mounted repo rather than your host directory.
apptainer exec $(bash apptainer/bind_live_repo.sh) \
    --bind "$CACHE":/cache --env TACKAI_CACHE=/cache --pwd /opt/repo \
    apptainer/training.sif python scripts/embeddings/generate_assay_embeddings.py --dry-run
```

Named apps wrap the same commands (`tack`, `predict`, `serve`, `train`,
`evaluate`, `pytest`, `notebook`): `apptainer run --app serve ...
apptainer/serve.sif --repo-id ...`. Without `--app`, `apptainer run` is
`python "$@"` inside `/opt/repo`:

```bash
apptainer run $(bash apptainer/bind_live_repo.sh) apptainer/inference.sif \
    -c "import tackai; print('ok')"
```

Run `apptainer run-help apptainer/<name>.sif` for each image's own examples.

### Operating notes

- **A host `PYTHONPATH` shadows `/opt/venv`.** Apptainer inherits the
  environment, so a loaded EasyBuild module still wins. Prefix runs with
  `env -u PYTHONPATH`, or use `--cleanenv` plus explicit `--env`.
- **`OMP_NUM_THREADS=1` is set in every image.** Keep it wherever torch and
  xgboost land in one process — they bundle separate `libomp` copies and
  segfault together. Override it (`--env OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK`)
  only for CPU-parallel training, and watch for that segfault.
- **Pre-fetch from the Hub on the login node.** Compute nodes have no reliable
  outbound internet. Point `HF_HOME` at the shared cache too: `$HOME` is over
  quota, and `huggingface_hub` downgrades a full disk to a `UserWarning` and
  carries on, so a `from_pretrained` can appear to hang or half-load silently.
- **`tack serve` context tables.** On Berzelius `cache/TACK` is empty, so the
  tables come from `--context-repo ailab-bio/TACK-Context-Encoding` over the
  network — first start on the login node. `--local-context` additionally needs
  a `manifest.json` in the cache, which a `--context-repo` run installs. Keep
  the `--context` JSON out of any ensemble directory: `XGBStackedEnsemble`
  treats every `.json` but `config.json` as a model file.
- **xgboost probes for a GPU even for CPU-only work.** On a host with a present
  but unusable GPU (`compute_mode=Prohibited`, i.e. any login node) `.fit()`
  raises `XGBoostError` even with `device='cpu'`, and `.predict()` uses the same
  `DMatrix` path — so treat plain inference as suspect there too. Take a GPU
  allocation and add `--nv`.

### Server lifecycle under Slurm

`tack serve` is loopback-only and stateless. Run it in the background inside
the same job, on the same node as whatever scores against it:

```bash
PORT_FILE="$TMPDIR/tack-$SLURM_JOB_ID.port"
apptainer exec ... apptainer/serve.sif tack serve ... --port 0 --port-file "$PORT_FILE" &
trap 'kill %1 2>/dev/null; rm -f "$PORT_FILE"' EXIT
# wait on /health before launching the client
```

The `trap` matters: a `kill -9` leaves the port file behind and a client then
connect-refuses against a dead server. Never bind `0.0.0.0` on a shared node,
and do not try to keep a server alive on a login node between sessions —
sessions run `Linger=no`, so even `nohup`ed processes are killed with no trace
in `squeue`.

## Develop against an image

Editing a `.py` on the host and re-running picks it up immediately; the venv
lives at `/opt/venv`, outside the bind-mounted `/opt/repo`. **Rebuild only for
dependency changes** — a new package or a bumped pin in `pyproject.toml`.

Quick checks:

```bash
apptainer exec $(bash apptainer/bind_live_repo.sh) \
    --bind "$CACHE":/cache --env TACKAI_CACHE=/cache \
    apptainer/training.sif python -c \
    "from tackai.fusion.data import FusionData; print(FusionData)"
```

### Jupyter

`inference.sif` and `training.sif` carry jupyterlab and a `notebook` app
listening on `$JUPYTER_PORT` (default 8888). Pick a **non-default** port — the
login node is shared:

```bash
JUPYTER_PORT=8899 apptainer run --app notebook $(bash apptainer/bind_live_repo.sh) \
    --bind "$CACHE":/cache --env TACKAI_CACHE=/cache \
    apptainer/training.sif          # add --nv inside a GPU allocation
```

`--notebook-dir=/opt/repo` means saves land in your repo through the bind mount.
Jupyter prints a URL with a token. If the job landed on a compute node, tunnel
to *that* node (`$SLURMD_NODENAME`, or `squeue -u $USER`):

```bash
ssh -L 8899:localhost:8899 x_steri@berzelius1.nsc.liu.se                       # login node
ssh -J x_steri@berzelius1.nsc.liu.se -L 8899:localhost:8899 x_steri@<node>     # via Slurm
```

From VS Code: Command Palette → "Jupyter: Specify Jupyter Server for
Connections" → "Existing" → paste that URL. The kernel is the container's own
`ipykernel`; no registration needed.

## Add a profile

Copy the closest `.def`, change the `%files` list and the `uv sync --extra ...`
line, and add a `%test` that imports whatever the new extra is for. Keep these
four decisions intact, since the rest depends on them:

1. **Plain `ubuntu:22.04`**, not `nvidia/cuda:*` — the torch/xgboost wheels
   vendor their own CUDA runtime, and `--nv` supplies the host driver.
2. **`uv python install 3.12` in `%post`** — the image brings its own Python.
3. **`UV_PROJECT_ENVIRONMENT=/opt/venv`, outside `/opt/repo`** — otherwise the
   live bind mount buries the installed packages.
4. **`%environment` exports `PATH`/`VIRTUAL_ENV`** so nothing needs activating.

Also keep `-o APT::Sandbox::User=root` on `apt-get` (rootless builds cannot drop
to the `_apt` user), use `mktemp -d` for any scratch path (rootless builds can
share the host's real `/tmp`), and install `libxrender1 libxext6 libsm6` for
`rdkit.Chem.Draw` plus `libgomp1` for xgboost/sklearn.

For a profile that does not fit a `pyproject.toml` extra: build a second venv
at its own path (`uv venv /opt/venv-other --python 3.10`) and select it per
`%apprun`; replay a conda-only `environment.yaml` with mamba rather than
hand-translating it. Keep anything that must survive the bind mount outside
`/opt/repo` (e.g. `/opt/vendor`) and point code at it with a variable set in
`%environment`.
