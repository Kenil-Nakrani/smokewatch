# SmokeWatch

Wildfire smoke early warning that runs on an NVIDIA Jetson.

A camera image goes in, a YOLO model finds smoke, and if the smoke keeps showing up
and growing, SmokeWatch raises an alert. Everything runs on the Jetson, so a remote
camera tower does not need fast internet.

![SmokeWatch detecting a real wildfire](docs/images/detection.gif)

*Real wildfire camera footage (HPWREN FIgLib). The top bar shows minutes since the fire started and the alert level.*

## How it decides

| Level | When |
|---|---|
| Clear | no smoke |
| Watch | weak smoke signal, only logged |
| Possible Fire | smoke in the same spot for 3 frames in a row |
| Confirmed Fire | that smoke grows by 20% or more, or fire appears inside it |

## Results on a real fire

Tested on 81 real camera frames, one per minute, from 40 minutes before to 40 minutes after a fire started.

| | Result |
|---|---|
| False alarms before the fire | 0 |
| Possible Fire | 4 minutes after the fire started |
| Confirmed Fire | 6 minutes after the fire started |
| Speed on the Jetson | about 13 frames per second |

The model is YOLOv8n trained on about 21,500 smoke and fire images ([D-Fire](https://github.com/wizbeans/FireDataset)). Smoke detection score: 0.81 mAP50.

## Dashboard

![SmokeWatch dashboard](docs/images/dashboard_running.png)

Smoke confidence over time. It stays at 0 until the fire starts (0 on the time axis), then crosses the alert line:

![Smoke confidence over time](docs/images/dashboard_chart.png)

Every alert is saved with a snapshot, and a person can mark it as Confirm or False alarm:

![Alert log](docs/images/dashboard_alert_log.png)

Inputs: a real fire sequence, an uploaded video, or a live USB camera.

## SmokeWatch 2: on-device LLM

An LLM running on the Jetson (through [Ollama](https://ollama.com)) adds two features:

1. **Incident reports.** Each alert becomes a short plain-English report.
2. **Ask the alert log.** Questions like "What was the reason for the latest alert?" are answered from the alert log only. If the answer is not there, it says "Not in the alert log."

In the dashboard, each alert has a **Write report** button, and an **Ask the alert log** box sits at the bottom. The sidebar lets you pick the LLM and shows whether Ollama is connected.

![LLM incident reports in the dashboard](docs/images/dashboard_llm_reports.png)

Asking the alert log a question. The answer (10 alerts) matches the real count:

![Ask the alert log](docs/images/dashboard_llm_qa.png)

Safety rules:

- The LLM never changes an alert level. The rule engine decides, and the LLM only writes about it.
- Every report is fact checked. A new number or a different alert level counts as a failure.
- If the check fails, the model takes more than 30 seconds, or Ollama is down, a fixed template report is used instead.
- For "how many" questions, Python counts the alerts and the LLM only reads the totals, because small LLMs count badly.

### Comparing two LLMs

Two 4-bit models on the same 8 alerts and 4 questions, on the Jetson:

| | Llama 3.2 3B | Qwen 2.5 3B |
|---|---|---|
| Reports that passed the fact check | 8/8 | 8/8 |
| Average time per report | 4.9 s | 7.2 s |
| Correct Q&A answers | 4/4 | 4/4 |
| Said "Not in the alert log" for an unknown question | yes | yes |

Notes: before Python did the counting, both models got "How many alerts?" wrong (7 and 5 instead of 8). Llama once replied with raw JSON instead of a sentence, and Qwen once wrote "grown" instead of "grew". Llama 3.2 3B is the default because it is faster.

![LLM report time per alert](docs/images/llm_compare.png)

*Time for each model to write each report on the Jetson. Dashed lines are the averages. Alert 12 is slower for both because it is the first call, when the model loads into memory.*

Run the comparison (results go to `outputs/llm_compare.csv` and `outputs/llm_reports.md`):

```bash
docker exec smokewatch python3 scripts/compare_llms.py --limit 8
docker exec smokewatch python3 scripts/plot_llm.py
```

## How to run

Docker image: `ultralytics/ultralytics:latest-jetson-jetpack6`

One-time setup on the Jetson:

```bash
git clone https://github.com/Kenil-Nakrani/smokewatch.git
cd smokewatch
docker run -d --name smokewatch --runtime nvidia --network host --ipc=host --restart unless-stopped \
  -v /dev:/dev --device-cgroup-rule='c 81:* rmw' \
  -v $(pwd):/app -w /app ultralytics/ultralytics:latest-jetson-jetpack6 sleep infinity
docker exec smokewatch pip install --no-cache-dir -r requirements.txt
```

Put the trained model at `weights/best.pt`, then start the dashboard:

```bash
docker exec smokewatch python3 -m streamlit run frontend/app.py --server.address 0.0.0.0 --server.port 8501
```

Open `http://<jetson-ip>:8501` in a browser.

For SmokeWatch 2, start Ollama and download the two models:

```bash
docker run -d --name ollama --runtime nvidia --restart unless-stopped -p 11434:11434 \
  -v ollama:/root/.ollama ollama/ollama:latest
docker exec ollama ollama pull llama3.2:3b
docker exec ollama ollama pull qwen2.5:3b
```

## Project files

- `backend/` detection and alert rules; `backend/llm.py` reports and Q&A with the LLM
- `frontend/app.py` the Streamlit dashboard
- `scripts/` training, testing on image folders, making the GIF, and `compare_llms.py` and `plot_llm.py`
- `tests/` unit tests (`docker exec smokewatch python3 -m pytest`)

## Data

- Training: [D-Fire](https://github.com/wizbeans/FireDataset) smoke and fire images
- Testing: [HPWREN FIgLib](https://www.hpwren.ucsd.edu/FIgLib/) real wildfire camera sequences

## Presentation

Slides: [SmokeWatch_Presentation.pptx](SmokeWatch_Presentation.pptx)
