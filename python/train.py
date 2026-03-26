"""
ChatBot avançado: Embeddings + Rede Neural
- Usa SentenceTransformer para embeddings semânticos
- Usa tf_keras legado por compatibilidade
- EarlyStopping, ModelCheckpoint e ReduceLROnPlateau
- Salva modelo no formato .keras
"""

import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import json
import logging
import pickle
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sentence_transformers import SentenceTransformer
from tf_keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tf_keras.layers import Dense, Dropout, Input
from tf_keras.models import Sequential

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent


class ChatBotTrainer:
    def __init__(self, intents_file=None, embedding_model_name="all-MiniLM-L6-v2"):
        self.intents_file = Path(intents_file) if intents_file else BASE_DIR / "json" / "intents.json"
        self.embedding_model = SentenceTransformer(embedding_model_name)
        self.model = None
        self.classes = []
        self.model_path = BASE_DIR / "model_chatbot.keras"
        self.classes_path = BASE_DIR / "classes.pkl"

    def normalize_text(self, text):
        text = str(text).strip().lower()
        text = " ".join(text.split())
        return text

    def prepare_training_data(self):
        if not self.intents_file.exists():
            raise FileNotFoundError(f"Arquivo de intents não encontrado: {self.intents_file}")

        with open(self.intents_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        if "intents" not in data or not isinstance(data["intents"], list):
            raise ValueError("O arquivo intents.json não possui a chave 'intents' em formato válido.")

        texts, labels = [], []
        ignored_patterns = {"sim", "não"}
        seen = set()

        for intent in data["intents"]:
            tag = intent.get("tag")
            patterns = intent.get("patterns", [])

            if not tag or not isinstance(patterns, list):
                continue

            for pattern in patterns:
                normalized = self.normalize_text(pattern)

                if not normalized or normalized in ignored_patterns:
                    continue

                pair = (normalized, tag)
                if pair in seen:
                    continue
                seen.add(pair)

                texts.append(normalized)
                labels.append(tag)

        if not texts:
            raise ValueError("Nenhum dado de treinamento válido foi encontrado no intents.json.")

        self.classes = sorted(set(labels))
        class_to_index = {tag: i for i, tag in enumerate(self.classes)}

        X = self.embedding_model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True
        ).astype(np.float32)

        y = np.array([class_to_index[tag] for tag in labels], dtype=np.int32)

        logger.info("Total de exemplos: %d", len(texts))
        logger.info("Total de classes: %d", len(self.classes))

        return X, y

    def build_model(self, input_size, output_size):
        model = Sequential([
            Input(shape=(input_size,)),
            Dense(256, activation="relu"),
            Dropout(0.5),
            Dense(256, activation="relu"),
            Dropout(0.3),
            Dense(output_size, activation="softmax")
        ])

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )

        model.summary()
        return model

    def train(self, epochs=100, batch_size=10):
        X, y = self.prepare_training_data()

        X_train, X_val, y_train, y_val = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

        self.model = self.build_model(X.shape[1], len(self.classes))

        checkpoint = ModelCheckpoint(
            filepath=str(self.model_path),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1
        )

        early_stop = EarlyStopping(
            monitor="val_accuracy",
            mode="max",
            patience=20,
            restore_best_weights=True,
            verbose=1
        )

        reduce_lr = ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=20,
            min_lr=1e-6,
            verbose=1
        )

        self.model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            verbose=1,
            callbacks=[checkpoint, early_stop, reduce_lr]
        )

        y_pred_probs = self.model.predict(X_val, verbose=0)
        y_pred = np.argmax(y_pred_probs, axis=1)

        report = classification_report(
            y_val,
            y_pred,
            target_names=self.classes,
            zero_division=0
        )
        logger.info("Relatório de classificação:\n%s", report)

        metadata = {
            "classes": self.classes,
            "num_classes": len(self.classes)
        }

        with open(self.classes_path, "wb") as f:
            pickle.dump(metadata, f)

        logger.info("Treinamento concluído e classes salvas com sucesso.")

    def load_trained_model(self):
        from tf_keras.models import load_model

        if not self.model_path.exists():
            raise FileNotFoundError(f"Modelo não encontrado: {self.model_path}")

        if not self.classes_path.exists():
            raise FileNotFoundError(f"Arquivo classes não encontrado: {self.classes_path}")

        self.model = load_model(str(self.model_path), compile=False)

        with open(self.classes_path, "rb") as f:
            metadata = pickle.load(f)

        if isinstance(metadata, dict) and "classes" in metadata:
            self.classes = metadata["classes"]
        else:
            self.classes = metadata

        logger.info("Modelo e classes carregados com sucesso.")

    def predict_intent(self, sentence, top_n=3, threshold=0.65):
        if self.model is None:
            raise RuntimeError("Modelo ainda não foi treinado ou carregado.")

        sentence = self.normalize_text(sentence)

        vec = self.embedding_model.encode(
            [sentence],
            convert_to_numpy=True,
            normalize_embeddings=True
        ).astype(np.float32)

        probs = self.model.predict(vec, verbose=0)[0]
        indices = probs.argsort()[::-1][:top_n]

        results = [(self.classes[i], float(probs[i])) for i in indices]
        filtered = [item for item in results if item[1] >= threshold]

        if not filtered:
            return [("sem_entendimento", float(results[0][1]))]

        return filtered


if __name__ == "__main__":
    np.random.seed(42)
    tf.random.set_seed(42)

    trainer = ChatBotTrainer()
    trainer.train()