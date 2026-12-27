# Health-Care-Chatbot

<img src="https://www.scnsoft.com/blog-pictures/healthcare/how-chatbots-and-ai-are-changing-the-healthcare-industry_1.png" alt="Healthcare AI" width="100%" />

## Overview

MedBot is an intelligent healthcare chatbot designed to provide immediate assistance for common medical inquiries. Using Natural Language Processing (NLP) with NLTK and deep learning classification via TensorFlow/Keras, MedBot can recognize user intent and provide relevant responses.

## Features

- **Symptom Detection**: Identifies potential health issues including:
  - Common Cold
  - Fever
  - Diabetes
  - Depression
  - Asthma

- **24/7 Availability**: Instant responses without waiting times

- **Prevention Guidance**: Offers evidence-based prevention tips and lifestyle recommendations

- **Symptom-Specific Responses**: Tailored advice based on detected symptoms

## Technology Stack

| Component | Technology |
|-----------|------------|
| NLP Engine | NLTK (Natural Language Toolkit) |
| ML Framework | TensorFlow/Keras |
| GUI Framework | Tkinter (Desktop) / Streamlit (Web) |
| Model Format | SavedModel & H5 |
| Web Framework | Streamlit |

## Installation

```bash
# Install dependencies
pip install nltk tensorflow numpy streamlit

# Run the desktop GUI
python gui.py

# Or run the web application
streamlit run app.py
```

## Usage

Simply run `gui.py` to launch the graphical interface. Enter health-related questions or symptoms in the text box and press Send to receive responses.

## Project Structure

```
├── gui.py                    # Graphical user interface
├── chatbot_py.py             # Core chatbot logic
├── intents.json              # Intent definitions and responses
├── chatbotmodel.h5           # Trained Keras model
├── chatbot_model.model/      # TensorFlow SavedModel
├── words.pkl                 # Processed vocabulary
├── classes.pkl               # Intent classifications
└── heart-disease.csv         # Dataset
```

## Medical Disclaimer

This chatbot is for informational purposes only and does not replace professional medical advice. For emergencies or serious health concerns, consult a qualified healthcare professional immediately.

## Project Assets

**Missing icon**: The `MedBot.jpg` file referenced in `gui.py` line 281 is not included in this repository. To run the desktop GUI:

1. Add a `MedBot.jpg` image to the project root, or
2. Replace `root.iconbitmap('MedBot.jpg')` in `gui.py` with `root.iconphoto(False, tkinter.PhotoImage())` and add a `root.wm_title("MedBot")` instead, or
3. Use the Streamlit web app instead: `streamlit run app.py` (no image required)

## Contributing

Contributions are welcome! Please open an issue first to discuss any changes.

## License

See [LICENSE](LICENSE) for details.

---

![MedBot Logo](https://github.com/Tejaa-18/Health-Care-Chatbot/raw/main/gui.py)

Created by Samarth Kumar Pal, Rakesh Kumar, Amber Kakkar, Akash Upadhyay

⭐ Star this repository if you find it useful!