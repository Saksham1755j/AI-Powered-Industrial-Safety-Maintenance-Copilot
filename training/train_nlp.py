"""
Training Script for Incident Classification NLP Model
Trains a PyTorch deep neural text classifier on labeled industrial safety incident reports.
Computes real training/validation metrics and saves weights to disk.
"""

import os
import re
import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

LABELED_INCIDENT_DATA = [
    # 0: PPE violation
    ("Worker entered construction site without hard hat or helmet", 0),
    ("Employee observed in crane zone missing high visibility safety vest", 0),
    ("Technician handling solvent chemicals without protective gloves", 0),
    ("Person in machine shop not wearing eye protection goggles", 0),
    ("Worker in grinding bay missing mandatory face shield", 0),
    ("Operator wearing casual sneakers instead of steel toe boots", 0),
    ("Missing respiratory mask in spray painting chamber", 0),
    ("Unprotected personnel observed walking near forklift aisle", 0),
    ("Worker removed hardhat while operating conveyor feeder", 0),
    ("Safety vest not worn by contractor during equipment maintenance", 0),

    # 1: Unsafe working condition
    ("Oil slick and grease spill located near primary walkway", 1),
    ("High voltage electrical cabinet left unlocked and unattended", 1),
    ("Blocked emergency fire exit door in warehouse section B", 1),
    ("Loose electrical wiring hanging exposed near metal scaffolding", 1),
    ("Missing handrail on elevated catwalk above mixing tanks", 1),
    ("Defective ladder with broken rungs used for overhead pipe repair", 1),
    ("Water leakage accumulating near heavy induction motor junction box", 1),
    ("Trip hazard caused by unspooled pneumatic hose across main floor", 1),
    ("Poor ventilation causing fumes buildup in solvent storage room", 1),
    ("Overcrowded storage bay blocking access to safety shower and eyewash", 1),

    # 2: Equipment concern
    ("Centrifugal water pump displaying abnormal screeching bearing noise", 2),
    ("Air compressor discharge temperature exceeding 92 degrees Celsius", 2),
    ("Heavy vibration detected in rotary induction motor shaft coupling", 2),
    ("Hydraulic pressure fluctuating erratically on hydraulic press line", 2),
    ("Cooling fan belt loose and slipping on ventilation blower", 2),
    ("Conveyor belt misaligned and rubbing against structural steel frame", 2),
    ("Gearbox oil level severely depleted with milky emulsification", 2),
    ("Overheating electric motor stator triggering thermal overload switch", 2),
    ("Steam valve leaking high pressure vapor at flange gasket", 2),
    ("Excessive acoustic noise from drive shaft suggesting gear tooth pitting", 2),

    # 3: Fire or smoke observation
    ("Dense black smoke observed rising from secondary transformer vault", 3),
    ("Small electrical fire spotted near conveyor control panel", 3),
    ("Chemical vapor ignition hazard with burning plastic odor in bay 3", 3),
    ("Sparks showering from faulty overhead crane busbar trolley", 3),
    ("Fire extinguisher pressure gauge indicates empty during inspection", 3),
    ("Hot sparks igniting wood packaging pallets in grinding area", 3),
    ("Thermal imaging camera detected 280C hot spot inside breaker box", 3),
    ("Smoldering rags saturated with solvent found in waste bin", 3),
    ("Automated fire alarm siren sounded in diesel generator enclosure", 3),
    ("Smoke billowing from overheated friction brake on overhead hoist", 3),

    # 4: Other incident
    ("Unauthorized visitor entered plant floor without security clearance", 4),
    ("Discrepancy in hazardous material inventory ledger during shift audit", 4),
    ("Contractor safety badge expired and denied access at main gate", 4),
    ("Routine environmental noise compliance audit conducted at perimeter", 4),
    ("Near miss report filed regarding forklift near pedestrian crossing", 4),
    ("Emergency radio communication check conducted between dispatch and bays", 4),
    ("First aid kit supplies replenished following monthly inspection", 4),
    ("Operator reported minor finger pinch while adjusting tool guard", 4),
    ("Shift handover log missing equipment maintenance sign-off", 4),
    ("Plant lighting outage in outdoor scrap storage yard", 4)
]

def build_vocab(texts: list) -> dict:
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for text in texts:
        clean = re.sub(r"[^\w\s]", " ", text.lower())
        for word in clean.split():
            if word not in vocab:
                vocab[word] = len(vocab)
    return vocab

def encode_text(text: str, vocab: dict, max_len: int = 32) -> list:
    clean = re.sub(r"[^\w\s]", " ", text.lower())
    indices = [vocab.get(tok, vocab["<UNK>"]) for tok in clean.split()]
    if len(indices) < max_len:
        indices += [vocab["<PAD>"]] * (max_len - len(indices))
    else:
        indices = indices[:max_len]
    return indices

def train_incident_classifier(
    save_model_path: str = "models/weights/incident_classifier.pt",
    save_meta_path: str = "models/weights/incident_classifier_meta.joblib",
    epochs: int = 25
) -> dict:
    from modules.nlp.incident_classifier import TextClassificationNet

    texts = [item[0] for item in LABELED_INCIDENT_DATA]
    labels = [item[1] for item in LABELED_INCIDENT_DATA]

    vocab = build_vocab(texts)
    X = [encode_text(t, vocab) for t in texts]
    y = labels

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    X_train_t = torch.tensor(X_train, dtype=torch.long)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    X_test_t = torch.tensor(X_test, dtype=torch.long)
    y_test_t = torch.tensor(y_test, dtype=torch.long)

    model = TextClassificationNet(
        vocab_size=len(vocab),
        embed_dim=64,
        num_classes=5
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        out = model(X_train_t)
        loss = criterion(out, y_train_t)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        test_out = model(X_test_t)
        test_preds = torch.argmax(test_out, dim=1).numpy()
        test_loss = float(criterion(test_out, y_test_t).item())

    acc = float(accuracy_score(y_test, test_preds))
    report = classification_report(y_test, test_preds, output_dict=True, zero_division=0)

    # Save weights and metadata
    os.makedirs(os.path.dirname(save_model_path), exist_ok=True)
    torch.save(model.state_dict(), save_model_path)
    joblib.dump({"vocab": vocab, "accuracy": acc, "report": report}, save_meta_path)

    metrics = {
        "accuracy": round(acc, 4),
        "test_loss": round(test_loss, 4),
        "vocab_size": len(vocab),
        "num_training_samples": len(X_train),
        "num_test_samples": len(X_test)
    }
    return metrics

if __name__ == "__main__":
    m = train_incident_classifier()
    print("NLP Model Trained Successfully:", m)
