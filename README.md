# MedBot

[![CI](https://github.com/Tejaa-18/Health-Care-Chatbot/actions/workflows/ci.yml/badge.svg)](https://github.com/Tejaa-18/Health-Care-Chatbot/actions/workflows/ci.yml)

A chatbot that gives general, sourced information about colds, fever, diabetes, depression and asthma. It runs on the web, on the desktop and in the terminal.

> **MedBot is not a medical device and doesn't diagnose.** Its content is based on NHS and WHO pages but has not been reviewed by a clinician. In an emergency in India, call **112**. For mental health support, call Tele-MANAS on **14416**.

![The MedBot web app answering a question about cold symptoms](docs/screenshot.png)

## Run it

You need Python 3.11, 3.12 or 3.13.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py           # web app, at http://localhost:8501
python gui.py                  # desktop app (needs Tkinter)
python -m medbot.cli           # terminal
```

## Deploy it

### Render

1. Push this repository to GitHub or fork it into your GitHub account.
2. In Render, choose **New > Blueprint** and select this repository.
3. Render will detect `render.yaml` and deploy the Dockerized Streamlit app.
4. Open the generated `*.onrender.com` URL; it is the public chat site.

The app requires no secrets. Render must allocate at least 1 GB of memory, and the free tier may be unavailable in some regions or accounts.

### Streamlit Community Cloud (free)

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub and choose **Create app**.
2. Pick this repository and branch, and set the file to `app.py`.
3. Choose **Deploy**. The default Python 3.12 works, and there are no secrets to set.

New commits to that branch are deployed automatically.

### Docker

```bash
docker build -t medbot .
docker run -p 8501:8501 medbot
```

The container listens on `$PORT` (8501 by default) and has a health check at `/_stcore/health`, so it also runs on hosts such as Render or Google Cloud Run. Allow about 1 GB of memory for TensorFlow.

## How it works

1. **Safety rules run first** (`medbot/safety.py`). Messages that suggest self-harm or an emergency get fixed advice and never reach the model. The rules prefer a false alarm to a miss.
2. **A small Keras network picks an intent** (`medbot/engine.py`) from the stemmed words in the message.
3. **MedBot says so when it isn't sure.** If it doesn't recognise most of the topic words, or its confidence is low, it asks the user to rephrase.

Every answer is written in advance in `data/intents.json`. Nothing is generated. The app doesn't store conversations.

### Accuracy

On two batches of phrases scored before they influenced the training data, MedBot chose the right intent for 60 of 69 questions it covers (87%), and correctly declined 21 of 23 it doesn't cover. Most misses were requests to rephrase, not wrong answers.

`python -m medbot.train` prints the score on `data/evaluation.json`. That score is higher because some of its misses were used to improve the training phrases.

### Limitations

- It understands English only, and each message on its own.
- It matches words, so it doesn't understand negation such as "I don't have a fever".
- The safety rules can't recognise every way of describing an emergency.

## Change what it knows

Edit `data/intents.json`, then retrain and test:

```bash
pip install -r requirements-dev.txt
python -m medbot.train         # takes under a minute on a CPU
pytest
```

Commit `models/` along with the intents, because a test fails if they don't match. Health claims need a source, and evaluation phrases must not be copied into the training data. Tests check both.

## Project structure

```
app.py                Web app (Streamlit)
gui.py                Desktop app (Tkinter)
medbot/
  engine.py           Turns a message into a reply
  safety.py           Emergency and crisis rules
  text.py             Text processing shared by training and chat
  train.py            Training and evaluation
  cli.py              Terminal chat
data/                 Intents, answers and evaluation phrases
models/               Trained model and its vocabulary
notebooks/            Separate heart disease analysis, not used by the chatbot
tests/                Automated tests
```

## Contributing

Please open an issue before a large change. Run `ruff check .`, `ruff format .` and `pytest` before you open a pull request.

## Credits and license

Created by Samarth Kumar Pal, Rakesh Kumar, Amber Kakkar and Akash Upadhyay. Released under the [MIT License](LICENSE).
