# rbio-1
![rbio Model Architecture](rbio_Brain+Cell.png)

rbio-1 is a reasoning model that was trained using predictions from Virtual Cell Models (VCMs) as soft verification during training. 

The Rbio model is based on Qwen2.5-3B-Instruct, which is licensed under the [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE). All modifications and further developments by CZI are released under the MIT License.

## Citation

Ana-Maria Istrate, Fausto Milletari, Fabrizio Castrotorres, Jakub Tomczak, Michaela Torkar, Donghui Li, Theofanis Karaletsos. rbio-1 - training scientific reasoning LLMs with biological world models as soft verifiers (2025) bioRxiv. DOI: https://doi.org/10.1101/2025.08.18.670981


## Model Variants
Rbio includes several variants based on the type of data or model used as a verifier during reinforcement learning.
Model Variant Name | Task, Purpose, or Description | Access URL or AWS Download link
| - | - | - |
Rbio1-EXP | Post-trained using direct experimental data as a "hard verifier” for maximum accuracy on related tasks. | s3://czi-rbio/rbio1-EXP/
Rbio1-MLP | Post-trained using a task-specific MLP as a "soft verifier”, demonstrating knowledge transfer from a smaller world model. | s3://czi-rbio/rbio1-MLP/
Rbio1-TF | Post-trained using signals (e.g., PMI scores) from the Transcriptformer foundation model as a “soft verifier”. | s3://czi-rbio/rbio1-TF/
Rbio1-GO | Post-trained using the Gene Ontology (GO) knowledge base as a “soft verifier” guiding the model with established biological facts via ROUGE metric. Includes information from all subsets of GO Ontology: GO-F (Molecular Function), GO-P (Biological Processes) and GO-C (Cellular Component)| s3://czi-rbio/rbio1-GO/
Rbio1-GO-C | Post-trained using the Gene Ontology (GO) knowledge base Cellular Component (GO-C) as a “soft verifier” guiding the model with established biological facts via ROUGE metric. | s3://czi-rbio/rbio1-GO-C/
Rbio1-GO-F | Post-trained using the Gene Ontology (GO) knowledge base Mollecular Function (GO-F) as a “soft verifier” guiding the model with established biological facts via Rouge metric. | s3://czi-rbio/rbio1-GO-F/
Rbio1-GO+EXP | Post-trained using both experimental data acting as a “hard verifier” on the task at hand and Gene Ontology (GO-all: GO-P + GO-C + GO-F) knowledge base as a “soft verifier” for biological facts consistency. | s3://czi-rbio/rbio1-GO+EXP/
Rbio1-TF+EXP | Post-trained using both experimental data acting as a “hard verifier” on the task at hand and Transcriptformer foundation model as “soft verifier” using PMI scores. | s3://czi-rbio/rbio1-TF+EXP/
Rbio1-TF+GO+EXP | Post-trained using: experimental data acting as a “hard verifier” on the task at hand; Transcriptformer foundation model as “soft verifier” using PMI scores; and Gene Ontology (GO-all: GO-P + GO-C + GO-F) knowledge base as a “soft verifier” for biological facts consistency. | s3://czi-rbio/rbio1-TF+GO+EXP/
Rbio1-TF+GO+MLP | Post-trained using: an MLP acting as a "soft verifier” of world-knowledge as seen through the lens of a smaller model; Transcriptformer foundation model as “soft verifier” using PMI scores; and Gene Ontology (GO-all: GO-P + GO-C + GO-F) knowledge base as a “soft verifier” for biological facts consistency/ | s3://czi-rbio/rbio1-TF+GO+MLP/
Rbio1-TF+GO+MLP+EXP | Post-trained using: experimental data acting as a “hard verifier” on the task at hand; Transcriptformer foundation model as “soft verifier” using PMI scores; Gene Ontology (GO-all: GO-P + GO-C + GO-F) knowledge base as a “soft verifier” for biological facts consistency; and MLP as a "soft verifier” of world-knowledge as rendered via a smaller model. | s3://czi-rbio/rbio1-TF+GO+MLP+EXP/

## Usage

We recommend creating a virtual env with:

```
python3 -m venv rbio-env
source rbio-env/bin/activate
pip3 install -r requirements.txt
```

### 1. Inference Scripts
The inference scripts will run an rbio model version on a list of user-provided questions. The script will automatically download the model weights from AWS S3. 

The model arguments are:

| argument | description | default_value |
| - | - | - |
| base_model_name | base model name | Qwen/Qwen2.5-3B-Instruct |
| rbio_model_ckpt | rbio_model_variation | rbio_TF_ckpt 
| results_output_folder | optional folder where to save the results | predictions |
| results_output_filename | optional filename for the results |results.csv |


### 2. Training Scripts
The training scripts demonstrate a minimal example of RBIO training with soft verification. This implementation uses soft verification against a simplified biological perturbation model based on a multi-layer perceptron (MLP).
For detailed instructions on running the training pipeline, see the README.md file in the `training/` subdirectory.

## Repository layout (rbio_dual fork)

This fork develops the dual primal/dual GRPO pipeline. The entrypoint is
[`rbio_dual.py`](rbio_dual.py); reusable logic lives in the `training/` package.

```
rbio_dual.py          # main train+eval entrypoint (config, rewards, orchestration)
generate_sft_traces.py# Claude teacher-trace generation for the SFT warm-start
inference.py
training/             # source package
  prompts.py            shared system/think prompts
  data.py               dataset loading + primal MLP-labeled generator
  generation.py         batched generation, held-out eval, Phase-A bridge (GenConfig)
  dual_utils.py         KG/dual prompts, dual dataset generator, dual eval, Phase-B
  rewards.py utils.py sft.py parsing.py
  genepert*.py mlp_train_test.py   # offline MLP-pipeline utilities
analysis/             # plotting + cross-seed aggregation (consume results JSON)
scripts/              # SLURM jobs (slurm_*.sh) + launch wrappers (submit_*.sh)
configs/              # run-config JSON files
ghost/                # frozen reference: original_training.py, training.py
data/  sft_traces/  results*/   # local only (gitignored)
```

## Local setup (cluster paths & credentials)

Cluster-specific absolute paths are treated like credentials and kept out of git.
Before running anything on the cluster, create the two local (gitignored) files:

```
# 1. cluster paths used by scripts/*.sh (container image + in-container paths)
cp env.local.sh.example env.local.sh   # then edit with your real paths

# 2. Anthropic API key for generate_sft_traces.py (first line = the key)
echo "sk-ant-..." > credentials.txt
```

The scripts in `scripts/` resolve the repo root from their own location
(`$BASH_SOURCE`) and `source env.local.sh`, so there are no hardcoded repo paths.
Launch them from anywhere, e.g.:

```
sbatch scripts/slurm_rbio_dual.sh --log <results_dir>
scripts/submit_seed_sweep.sh --config configs/4B_long_3seed.json --parent <results_dir>
```

Data, model weights, results, and `PerturbQA/kg|gene_summary` are not tracked;
fetch the PerturbQA data with `PerturbQA/download_data.py`.

## Code of Conduct

This project adheres to the Contributor Covenant [code of conduct](https://github.com/chanzuckerberg/.github/blob/master/CODE_OF_CONDUCT.md). By participating, you are expected to uphold this code. Please report unacceptable behavior to [opensource@chanzuckerberg.com](mailto:opensource@chanzuckerberg.com).

## Reporting Security Issues

If you believe you have found a security issue, please responsibly disclose by contacting us at [security@chanzuckerberg.com](mailto:security@chanzuckerberg.com).
