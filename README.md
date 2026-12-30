# Medical Bot

[![CI](https://github.com/Tejaa-18/Health-Care-Chatbot/actions/workflows/ci.yml/badge.svg)](https://github.com/Tejaa-18/Health-Care-Chatbot/actions/workflows/ci.yml)

A chatbot that gives general, sourced information about more than 3,000 health conditions. It runs on the web, on the desktop and in the terminal.

- **Chat:** symptoms, causes, treatment, prevention and when to see a doctor.
- **Chat history:** reopen or delete past chats. They are kept in the visitor's own browser.
- **Photo check:** add a photo of a skin or eye problem, answer guided questions, and get possible conditions, instructions and a summary to show a doctor.

> **Medical Bot is not a medical device and doesn't diagnose.** Its content comes from NHS, WHO and US National Institutes of Health pages but has not been reviewed by a clinician. In an emergency in India, call **112**. For mental health support, call Tele-MANAS on **14416**.

![The Medical Bot web app answering a question about typhoid](docs/screenshot.png)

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

### Render (free)

The live app is at [medbot-yenx.onrender.com](https://medbot-yenx.onrender.com). Render redeploys it from `main` after each change.

To set up another copy, sign in at [render.com](https://render.com), choose **New > Web Service**, and pick this repository. Render finds the `Dockerfile`. Choose the **Free** plan and set the health check path to `/_stcore/health`. There are no secrets to set.

A free Render app sleeps after 15 minutes without visitors, and the next visit takes about a minute to load.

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

The container listens on `$PORT` (8501 by default) and has a health check at `/_stcore/health`, so it also runs on hosts such as Google Cloud Run. It fits in 512 MB of memory.

## How it works

1. **Safety rules run first** (`medbot/safety.py`). Messages that suggest self-harm or an emergency get urgent advice before anything else. The rules prefer a false alarm to a miss.
2. **Questions about doses or combining medicines** always get the same answer: ask a pharmacist or doctor.
3. **The library looks for a condition by name** (`medbot/library.py`), including everyday names such as "piles" and "loose motions".
4. **A small neural network handles the rest** (`medbot/engine.py`): greetings, finding a doctor, and symptoms of a few common illnesses described in the user's own words.
5. **If nothing fits, it says so**, and suggests conditions with similar names.

Nothing is generated. Every answer is written in advance or quoted from the library.

### Where the information comes from

| File | Content |
| --- | --- |
| `data/library.json.gz` | 3,798 documents on 3,133 conditions, from MedQuAD |
| `data/conditions.json` | 31 short entries based on current NHS and WHO pages, plus everyday names |
| `data/intents.json` | Answers about common illnesses, and small talk |

The library covers many rare diseases, but not every disease. For example, it has nothing on leptospirosis. Its text was collected before 2020, so each answer says so and links to its source.

### The photo check

**The app doesn't analyse the photo.** The user looks at it while answering questions about where the problem is, how it looks and how it feels. Rules in `medbot/photo.py` compare the answers with 20 skin and eye conditions as the NHS and WHO describe them. Danger signs always come first.

An automatic prediction was considered and left out. In [one test](https://github.com/NT1906/AI_based_Symptom_Checker/issues/303) on 1,341 photos taken by the public, an openly available skin model was right in only 12.5% of its findings, and had no correct findings on dark skin.

### Privacy

- Chats are stored in the visitor's browser, and the server writes none of them to disk. It holds the open session in memory.
- Photos are never stored. Location and camera details are removed before the photo goes into the downloadable summary.
- The desktop and terminal apps don't keep any history.

### Accuracy

On 50 new questions, scored once before any fixes, Medical Bot:

- answered 30 of 40 questions about conditions with the right topic, declined 8, and got 2 wrong
- declined all 10 unrelated questions

Some of those misses have since been fixed. `python -m medbot.train` and the tests also score `data/evaluation.json` and `data/library_evaluation.json`. Those scores are higher because the questions were used to improve the app.

The photo check has only been tested against textbook descriptions, not real cases.

### Limitations

- It understands English only, and each message on its own.
- It matches words, so it doesn't understand negation such as "I don't have a fever".
- The safety rules can't recognise every way of describing an emergency.
- The library is written for the United States, so its advice may differ from Indian practice.

## Change what it knows

To add a condition or an everyday name, edit `data/conditions.json` and run `pytest`. No training is needed.

To rebuild the library, clone [MedQuAD](https://github.com/abachaa/MedQuAD) and run `python -m medbot.build_library <path to the clone>`.

To change the phrases the network recognises, edit `data/intents.json`, then retrain and test:

```bash
pip install -r requirements-dev.txt
python -m medbot.train         # takes under a minute on a CPU
pytest
```

TensorFlow is only needed for training. The app runs the trained network with NumPy.

Commit `models/` along with the intents, because a test fails if they don't match. Health claims need a source, and evaluation phrases must not be copied into the training data. Tests check both.

## Project structure

```
app.py                Web app (Streamlit)
gui.py                Desktop app (Tkinter)
medbot/
  engine.py           Turns a message into a reply
  library.py          Finds conditions by name
  photo.py            Photo check
  history.py          Reads and writes past chats
  browser_storage.py  Keeps chats in the browser
  build_library.py    Builds the library from MedQuAD
  safety.py           Emergency and crisis rules
  text.py             Text processing shared by training and chat
  train.py            Training and evaluation
  cli.py              Terminal chat
data/                 Library, conditions, intents and evaluation phrases
models/               Trained model and its vocabulary
notebooks/            Separate heart disease analysis, not used by the chatbot
tests/                Automated tests
```

## Contributing

Please open an issue before a large change. Run `ruff check .`, `ruff format .` and `pytest` before you open a pull request.

## Credits and license

Created by Samarth Kumar Pal, Rakesh Kumar, Amber Kakkar and Akash Upadhyay. Released under the [MIT License](LICENSE).

The library is adapted from [MedQuAD](https://github.com/abachaa/MedQuAD) (Ben Abacha and Demner-Fushman, "A Question-Entailment Approach to Question Answering", BMC Bioinformatics, 2019), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The text was shortened, cleaned up and regrouped by condition.
