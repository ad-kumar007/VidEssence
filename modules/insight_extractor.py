import spacy
import re

nlp = spacy.load("en_core_web_sm")

def extract_insights(text):
    doc = nlp(text)
    entities = [(ent.text, ent.label_) for ent in doc.ents]

    # Regex for stats and figures
    numbers = re.findall(r'\b\d+\.?\d*%?|\$\d+|\d{4}\b', text)

    return {
        "named_entities": entities,
        "figures": numbers
    }
