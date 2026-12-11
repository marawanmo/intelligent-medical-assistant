\# 🩺 Intelligent Medical Assistant (Educational Multi-Agent Prototype)



A multi-agent AI system that analyzes \*\*chest X-ray images\*\*, \*\*symptom text\*\*, and \*\*laboratory results\*\* (including PDF reports) to produce a preliminary \*\*educational\*\* assessment with evidence links and explicit uncertainty.



> ⚠️ \*\*Educational prototype only.\*\* Uses public (PneumoniaMNIST) and synthetic data. Output is \*\*NOT\*\* a clinical diagnosis.



\---



\## Architecture



```mermaid

graph TD;

&#x20;   START(\[start]) --> orchestrator

&#x20;   orchestrator --> image\_agent

&#x20;   orchestrator --> clinical\_agent

&#x20;   orchestrator --> lab\_agent

&#x20;   image\_agent --> research\_agent

&#x20;   clinical\_agent --> research\_agent

&#x20;   lab\_agent --> research\_agent

&#x20;   research\_agent --> verifier\_agent

&#x20;   verifier\_agent -.conflict.-> image\_reanalysis

&#x20;   image\_reanalysis --> research\_agent

&#x20;   verifier\_agent -.finalize / abstain.-> report\_agent

&#x20;   report\_agent --> END(\[end])

```



| Agent | Role | Tools |

|---|---|---|

| Orchestrator | Detects available modalities, plans, flags missing data | Groq LLM |

| Image agent | Classifies X-ray + Grad-CAM; second opinion on conflict | PyTorch CNN, Grad-CAM, Gemini |

| Clinical agent | Extracts symptoms, history, danger signs | Groq LLM, knowledge retrieval |

| Lab agent | Flags values vs reference ranges, parses PDF reports | Pandas, pypdf |

| Research agent | Retrieves and validates published evidence | PubMed E-utilities |

| Verifier agent | Detects conflicts, triggers re-analysis loop, abstains | Validation functions, Groq LLM |

| Report agent | Builds final report and PDF | Groq LLM, ReportLab |



\*\*Agentic behavior:\*\* if image findings conflict with symptoms/labs, the verifier requests a second image analysis and a targeted literature search. If evidence remains insufficient, the system \*\*abstains\*\*.



\---



\## Results (8 synthetic cases)



| Metric | Multi-agent | Single-agent baseline |

|---|---|---|

| Lab flag accuracy | \*\*1.00\*\* | 0.92 |

| Citation correctness | \*\*1.00\*\* | 0.00 |

| Abstention on incomplete cases | \*\*1.00\*\* | 0.50 |

| False abstention on complete cases | 0.17 | 0.00 |

| Conflict detection rate | 1.00 | n/a |

| Avg latency (s) | 33.6 | 8.9 |

| Avg tokens | 5139 | 2190 |

| Tool-call success rate | 1.00 | 1.00 |



CNN image classifier (PneumoniaMNIST test set, 64×64): \*\*macro F1 0.857\*\*, accuracy 0.877.



\---



\## Tech Stack



LangGraph · Groq (`openai/gpt-oss-20b`) · Gemini (`gemini-3.5-flash-lite`) · PyTorch · Grad-CAM · Pandas · PubMed E-utilities · Streamlit · ReportLab



\---



\## Setup



```bash

git clone <your-repo-url>

cd medical\_assistant

python -m venv venv

venv\\Scripts\\activate          # Windows

\# source venv/bin/activate     # Linux / Mac

pip install -r requirements.txt

```



Create a `.env` file:



```text

GROQ\_API\_KEY=your\_groq\_key

GEMINI\_API\_KEY=your\_gemini\_key

NCBI\_EMAIL=your\_email@example.com

```



Free keys: \[Groq](https://console.groq.com/keys) · \[Google AI Studio](https://aistudio.google.com/apikey)



\---



\## Run



```bash

python check\_env.py          # verify environment

python download\_data.py      # download PneumoniaMNIST

python train\_cnn.py          # train the CNN (\~3 min on CPU)

python generate\_cases.py     # create synthetic cases

python graph.py              # run one case through the graph

python evaluate.py           # multi-agent vs baseline evaluation

streamlit run app.py         # launch the UI

```



\---



\## Project Structure



```

├── agents/          # orchestrator, image, clinical, lab, research, verifier, report, shared state

├── tools/           # LLM client, CNN, Grad-CAM, Gemini, labs, PubMed, PDF parser

├── data/            # samples, synthetic cases, lab PDF reports

├── models/          # trained CNN weights

├── outputs/         # heatmaps, reports, evaluation results

├── graph.py         # LangGraph workflow

├── baseline.py      # single-agent baseline

├── evaluate.py      # evaluation

└── app.py           # Streamlit UI

```



\---



\## Limitations



\- Small evaluation set (8 hand-crafted synthetic cases).

\- Images and clinical data are synthetic pairings, not real patients.

\- Low-resolution images (64×64) limit both CNN and vision-LLM.

\- CNN can be overconfident on wrong predictions (handled by the verifier loop).

\- Free-tier API models and quotas may change.



\---



\## Disclaimer



This project is for \*\*educational purposes only\*\*. It is not a medical device and must not be used for diagnosis or treatment decisions.

