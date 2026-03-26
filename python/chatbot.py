import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import json
import logging
import pickle
import random
import re
import unicodedata
from pathlib import Path
from typing import List, Optional, Tuple

import mysql.connector
import numpy as np
import tf_keras as keras
import wikipedia
from mysql.connector import Error
from sentence_transformers import SentenceTransformer

try:
    from ddgs import DDGS
except Exception:
    try:
        from duckduckgo_search import DDGS
    except Exception:
        DDGS = None


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent

CONFIG = {
    "ERROR_THRESHOLD": float(os.getenv("ERROR_THRESHOLD", 0.35)),
    "HIGH_CONFIDENCE_THRESHOLD": float(os.getenv("HIGH_CONFIDENCE_THRESHOLD", 0.70)),
    "MODEL_PATH": BASE_DIR / "model_chatbot.keras",
    "CLASSES_PATH": BASE_DIR / "classes.pkl",
    "INTENTS_PATH": BASE_DIR / "json" / "intents.json",
    "EMBEDDING_MODEL_NAME": os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2"),
    "MYSQL_CONFIG": {
        "host": os.getenv("DB_HOST", "localhost"),
        "user": os.getenv("DB_USER", "root"),
        "password": os.getenv("DB_PASSWORD", "1011"),
        "port": int(os.getenv("DB_PORT", 3308)),
        "database": os.getenv("DB_NAME", "chatbot_db"),
    }
}


class MySQLManager:
    def __init__(self, config: dict):
        self.config = config
        self._validate_database_name()
        self._create_database()
        self._create_tables()

    def _validate_database_name(self):
        db_name = self.config["database"]
        if not re.fullmatch(r"[A-Za-z0-9_]+", db_name):
            raise ValueError("Nome do banco de dados inválido. Use apenas letras, números e underscore.")

    def _connect_no_db(self):
        return mysql.connector.connect(
            host=self.config["host"],
            user=self.config["user"],
            password=self.config["password"],
            port=self.config["port"]
        )

    def _connect_with_db(self):
        return mysql.connector.connect(
            host=self.config["host"],
            user=self.config["user"],
            password=self.config["password"],
            port=self.config["port"],
            database=self.config["database"]
        )

    def _create_database(self):
        conn = None
        cursor = None
        try:
            conn = self._connect_no_db()
            cursor = conn.cursor()
            cursor.execute(
                f"CREATE DATABASE IF NOT EXISTS {self.config['database']} "
                "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
            )
            conn.commit()
            logger.info("Banco de dados pronto.")
        except Error as e:
            logger.error("Erro ao criar banco: %s", e)
            raise
        finally:
            if cursor:
                cursor.close()
            if conn:
                conn.close()

    def _column_exists(self, cursor, table_name: str, column_name: str) -> bool:
        cursor.execute(f"SHOW COLUMNS FROM {table_name} LIKE %s", (column_name,))
        return cursor.fetchone() is not None

    def _create_tables(self):
        conn = None
        cursor = None
        try:
            conn = self._connect_with_db()
            cursor = conn.cursor()

            cursor.execute("""
            CREATE TABLE IF NOT EXISTS usuarios (
                id INT AUTO_INCREMENT PRIMARY KEY,
                nome VARCHAR(100) NOT NULL,
                email VARCHAR(150) NOT NULL UNIQUE,
                senha VARCHAR(255) NOT NULL,
                criado_em TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """)

            cursor.execute("""
            CREATE TABLE IF NOT EXISTS interacoes (
                id INT AUTO_INCREMENT PRIMARY KEY,
                pergunta_usuario TEXT NOT NULL,
                resposta_bot TEXT NOT NULL,
                intent_detectada VARCHAR(100) DEFAULT 'desconhecida',
                fallback_usado VARCHAR(50) DEFAULT 'nenhum',
                confianca DECIMAL(7,6) DEFAULT 0.000000,
                criado_em TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """)

            if not self._column_exists(cursor, "interacoes", "fallback_usado"):
                cursor.execute("""
                    ALTER TABLE interacoes
                    ADD COLUMN fallback_usado VARCHAR(50) DEFAULT 'nenhum' AFTER intent_detectada
                """)

            if not self._column_exists(cursor, "interacoes", "criado_em"):
                cursor.execute("""
                    ALTER TABLE interacoes
                    ADD COLUMN criado_em TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                """)

            conn.commit()
            logger.info("Tabelas 'usuarios' e 'interacoes' prontas.")
        except Error as e:
            logger.error("Erro ao criar tabelas: %s", e)
            raise
        finally:
            if cursor:
                cursor.close()
            if conn:
                conn.close()

    def save_interaction(
        self,
        user_msg: str,
        bot_response: str,
        intent: str = "desconhecida",
        confidence: float = 0.0,
        fallback_used: str = "nenhum"
    ):
        conn = None
        cursor = None
        try:
            conn = self._connect_with_db()
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO interacoes
                (pergunta_usuario, resposta_bot, intent_detectada, fallback_usado, confianca)
                VALUES (%s, %s, %s, %s, %s)
            """, (user_msg, bot_response, intent, fallback_used, confidence))
            conn.commit()
        except Error as e:
            logger.error("Erro ao salvar interação no MySQL: %s", e)
        finally:
            if cursor:
                cursor.close()
            if conn:
                conn.close()


class ChatBot:
    def __init__(self):
        self.model = None
        self.intents = None
        self.classes = None
        self.mysql = None
        self.embedding_model = None

        self.conversational_intents = {
            "saudacao",
            "estado_bot",
            "estado_usuario_positivo",
            "estado_usuario_negativo",
            "agradecimento",
            "despedida",
            "desculpas",
            "humor",
            "solidao",
            "familia",
            "conselho",
            "incentivo_cognitivo",
            "saude_remedio",
            "saude_bem_estar",
            "lembrancas",
            "curiosidade",
            "capacidades",
            "duvida_quem_e",
            "feedback_positivo",
            "confirmacao",
            "negacao",
            "sem_entendimento"
        }

        self._load_files()
        self._init_mysql()
        wikipedia.set_lang("pt")

    def _load_files(self):
        try:
            if not CONFIG["MODEL_PATH"].exists():
                raise FileNotFoundError(f"Modelo não encontrado em: {CONFIG['MODEL_PATH']}")
            if not CONFIG["INTENTS_PATH"].exists():
                raise FileNotFoundError(f"Arquivo intents não encontrado em: {CONFIG['INTENTS_PATH']}")
            if not CONFIG["CLASSES_PATH"].exists():
                raise FileNotFoundError(f"Arquivo classes não encontrado em: {CONFIG['CLASSES_PATH']}")

            self.model = keras.models.load_model(str(CONFIG["MODEL_PATH"]), compile=False)

            with open(CONFIG["INTENTS_PATH"], "r", encoding="utf-8") as f:
                self.intents = json.load(f)

            with open(CONFIG["CLASSES_PATH"], "rb") as f:
                loaded = pickle.load(f)

            if isinstance(loaded, dict) and "classes" in loaded:
                self.classes = loaded["classes"]
            else:
                self.classes = loaded

            self.embedding_model = SentenceTransformer(CONFIG["EMBEDDING_MODEL_NAME"])
            logger.info("Modelo, intents, classes e embeddings carregados com sucesso.")
        except Exception as e:
            logger.error("Erro ao carregar arquivos do chatbot: %s", e)
            raise

    def _init_mysql(self):
        try:
            self.mysql = MySQLManager(CONFIG["MYSQL_CONFIG"])
            logger.info("MySQL conectado com sucesso.")
        except Exception as e:
            logger.warning("MySQL indisponível. O bot seguirá sem banco. Motivo: %s", e)
            self.mysql = None

    def _remove_accents(self, text: str) -> str:
        return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("utf-8")

    def _normalize_text(self, text: str) -> str:
        text = self._remove_accents(str(text).lower().strip())
        text = re.sub(r"[^\w\s?/-]", "", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def _get_short_conversation_response(self, text: str) -> Optional[str]:
        text_norm = self._normalize_text(text)

        greeting_patterns = [
            r"\boi\b",
            r"\bola\b",
            r"\be ai\b",
            r"\bopa\b",
            r"\bei\b",
            r"\bbom dia\b",
            r"\bboa tarde\b",
            r"\bboa noite\b",
            r"\balo\b"
        ]

        bot_status_patterns = [
            r"\bcomo voce esta\b",
            r"\bcomo vai\b",
            r"\bvoce esta bem\b",
            r"\besta tudo bem com voce\b",
            r"\btudo bem com voce\b"
        ]

        generic_wellbeing_patterns = [
            r"\btudo bem\b"
        ]

        thanks_patterns = [
            r"\bobrigado\b",
            r"\bobrigada\b",
            r"\bvaleu\b",
            r"\bmuito obrigado\b",
            r"\bmuito obrigada\b"
        ]

        if any(re.search(p, text_norm) for p in greeting_patterns):
            if re.search(r"\btudo bem\b", text_norm):
                if "boa noite" in text_norm:
                    return "Boa noite! Tudo bem por aqui. Como posso ajudar você?"
                if "boa tarde" in text_norm:
                    return "Boa tarde! Tudo bem por aqui. Como posso ajudar você?"
                if "bom dia" in text_norm:
                    return "Bom dia! Tudo bem por aqui. Como posso ajudar você?"
                return "Olá! Tudo bem por aqui. Como posso ajudar você?"

            if "boa noite" in text_norm:
                return "Boa noite! Como posso ajudar você hoje?"
            if "boa tarde" in text_norm:
                return "Boa tarde! Como posso ajudar você hoje?"
            if "bom dia" in text_norm:
                return "Bom dia! Como posso ajudar você hoje?"
            return "Olá! Como posso ajudar você hoje?"

        if any(re.search(p, text_norm) for p in bot_status_patterns):
            return "Estou bem e pronto para ajudar você."

        if any(re.search(p, text_norm) for p in generic_wellbeing_patterns):
            return "Tudo bem por aqui. Como posso ajudar você?"

        if any(re.search(p, text_norm) for p in thanks_patterns):
            return "De nada."

        if text_norm in {"ok", "beleza", "certo", "perfeito", "blz", "joia", "jóia"}:
            return "Certo."

        return None

    def _predict_intent(self, text: str) -> List[dict]:
        if not text or not text.strip():
            return []

        if self.model is None or self.embedding_model is None or not self.classes:
            logger.error("Modelo, embeddings ou classes não carregados.")
            return []

        try:
            vec = self.embedding_model.encode(
                [self._normalize_text(text)],
                convert_to_numpy=True,
                normalize_embeddings=True
            ).astype(np.float32)

            result = self.model.predict(vec, verbose=0)[0]

            results = [
                {"intent": self.classes[i], "probability": float(prob)}
                for i, prob in enumerate(result)
                if float(prob) >= CONFIG["ERROR_THRESHOLD"]
            ]
            results.sort(key=lambda x: x["probability"], reverse=True)
            return results
        except Exception as e:
            logger.error("Erro em _predict_intent: %s", e)
            return []

    def _get_response_from_intent(self, tag: str) -> Optional[str]:
        if not self.intents or "intents" not in self.intents:
            return None

        for intent in self.intents["intents"]:
            if intent.get("tag") == tag:
                responses = intent.get("responses", [])
                if responses:
                    return random.choice(responses)

        return None

    def _detect_year(self, text: str) -> Optional[str]:
        years = re.findall(r"\b(1[0-9]{3}|20[0-9]{2})\b", str(text))
        return years[0] if years else None

    def _is_bare_year_query(self, text: str) -> bool:
        text_norm = self._normalize_text(text)
        year = self._detect_year(text_norm)

        if not year:
            return False

        cleaned = re.sub(rf"\b{year}\b", "", text_norm).strip()
        cleaned = re.sub(r"\b(quero saber|me fale|fale|sobre|do ano|de|ano)\b", "", cleaned).strip()
        cleaned = re.sub(r"\s+", " ", cleaned).strip()

        return cleaned == ""

    def _is_event_query(self, text: str) -> bool:
        text_norm = self._normalize_text(text)

        event_patterns = [
            r"\beventos\b",
            r"\bacontecimentos\b",
            r"\bo que ocorreu\b",
            r"\bo que aconteceu\b",
            r"\bfatos\b",
            r"\bmarcos\b",
            r"\bprincipais eventos\b",
            r"\beventos gerais\b",
            r"\bacontecimentos gerais\b"
        ]

        return any(re.search(p, text_norm) for p in event_patterns)

    def _is_factual_query(self, text: str) -> bool:
        text_norm = self._normalize_text(text)

        short_conversation_blocks = {
            "tudo bem", "tudo bem?", "como vai", "oi", "ola", "bom dia", "boa tarde", "boa noite"
        }
        if text_norm in short_conversation_blocks:
            return False

        patterns = [
            r"\bquem e\b",
            r"\bo que e\b",
            r"\bo que foi\b",
            r"\bo que aconteceu\b",
            r"\bo que ocorreu\b",
            r"\bquando foi\b",
            r"\bonde fica\b",
            r"\bpor que\b",
            r"\bqual e\b",
            r"\bhistoria de\b",
            r"\bsignificado de\b",
            r"\bdefinicao de\b",
            r"\bconceito de\b",
            r"\bexplica\b",
            r"\bme fale sobre\b",
            r"\bquero saber sobre\b",
            r"\b\d{4}\b"
        ]
        return any(re.search(p, text_norm) for p in patterns)

    def _build_search_query(self, text: str) -> str:
        text_norm = self._normalize_text(text)
        year = self._detect_year(text_norm)

        if year and self._is_event_query(text_norm):
            return year

        if year and self._is_bare_year_query(text_norm):
            return year

        cleaned = re.sub(r"\beventos gerais\b", "acontecimentos", text_norm)
        cleaned = re.sub(r"\bquero saber sobre\b", "", cleaned).strip()
        cleaned = re.sub(r"\s+", " ", cleaned).strip()

        return cleaned if cleaned else text.strip()

    def _pick_best_wikipedia_title(self, results: List[str], original_query: str) -> Optional[str]:
        if not results:
            return None

        year = self._detect_year(original_query)
        normalized_results = [(title, self._normalize_text(title)) for title in results]

        if year:
            exact_year_matches = [
                title for title, norm_title in normalized_results
                if norm_title == year
            ]
            if exact_year_matches:
                return exact_year_matches[0]

            strong_year_matches = [
                title for title, norm_title in normalized_results
                if year in norm_title
            ]
            if strong_year_matches:
                return strong_year_matches[0]

        return results[0]

    def _extract_event_lines_from_year_page(self, page_content: str, year: str) -> List[str]:
        if not page_content:
            return []

        lines = [line.strip() for line in page_content.replace("\r", "").split("\n") if line.strip()]

        event_lines = []
        inside_event_section = False

        stop_sections = {
            "nascimentos", "nascimento", "mortes", "morte", "falecimentos",
            "arte", "cultura", "cinema", "televisao", "musica",
            "esportes", "desporto", "economia", "politica",
            "referencias", "ver tambem", "notas",
            "feriados", "premios", "religiao"
        }

        for line in lines:
            normalized = self._normalize_text(line)

            if normalized in {"eventos", "acontecimentos"}:
                inside_event_section = True
                continue

            if inside_event_section and normalized in stop_sections:
                break

            if inside_event_section:
                if len(line) < 20:
                    continue
                if line.startswith("=") and line.endswith("="):
                    continue
                if year and year in line and len(line) < 35:
                    continue
                event_lines.append(line)

        if event_lines:
            return event_lines

        useful_lines = []
        for line in lines:
            if len(line) < 35:
                continue
            if year and year in line and len(line) < 45:
                continue
            useful_lines.append(line)

        return useful_lines[:20]

    def _remove_leading_date(self, line: str) -> str:
        line = re.sub(r"^\d{1,2}\s+de\s+[a-zçãéíóúâêôà]+\s*[-–—]\s*", "", line, flags=re.IGNORECASE)
        line = re.sub(r"^[a-zçãéíóúâêôà]+\s*[-–—]\s*", "", line, flags=re.IGNORECASE)
        return line.strip()

    def _event_score(self, line: str, year: str) -> int:
        line_norm = self._normalize_text(line)
        score = 0

        keywords_importantes = [
            "guerra", "tratado", "revolucao", "independencia",
            "presidente", "eleicao", "crise", "ataque", "acordo",
            "morto", "morre", "assassinato", "fim", "inicio",
            "imperio", "queda", "fundado", "fundacao",
            "pandemia", "epidemia", "armisticio", "golpe",
            "constituicao", "explosao", "bomba", "conflito",
            "massacre", "independente", "invasao"
        ]

        keywords_muito_relevantes = [
            "primeira guerra mundial", "segunda guerra mundial", "tratado",
            "armisticio", "pandemia", "gripe espanhola",
            "revolucao", "independencia", "assassinato",
            "queda do imperio"
        ]

        penalidades = [
            "extincao", "periquito", "animal", "especie",
            "nascimento", "aniversario", "festival", "premio",
            "campeonato local"
        ]

        for kw in keywords_importantes:
            if kw in line_norm:
                score += 3

        for kw in keywords_muito_relevantes:
            if kw in line_norm:
                score += 5

        for kw in penalidades:
            if kw in line_norm:
                score -= 4

        if re.search(r"\d{1,2}\s+de", line_norm):
            score += 1

        if any(p in line_norm for p in [
            "brasil", "estados unidos", "russia", "alemanha",
            "franca", "reino unido", "japao"
        ]):
            score += 1

        if len(line) > 60:
            score += 1

        if year and year in line_norm:
            score -= 1

        return score

    def _is_too_similar_event(self, line_a: str, line_b: str) -> bool:
        a = set(self._normalize_text(self._remove_leading_date(line_a)).split())
        b = set(self._normalize_text(self._remove_leading_date(line_b)).split())

        if not a or not b:
            return False

        intersection = len(a & b)
        smaller = min(len(a), len(b))
        return smaller > 0 and (intersection / smaller) >= 0.75

    def _shorten_event_text(self, text: str, max_len: int = 180) -> str:
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) <= max_len:
            return text
        corte = text[:max_len].rsplit(" ", 1)[0].strip()
        return corte + "..."

    def _format_year_events_response(self, year: str, event_lines: List[str], limit: int = 5) -> Optional[str]:
        if not event_lines:
            return None

        eventos_pontuados = []
        vistos_norm = set()

        for line in event_lines:
            line = re.sub(r"\[[^\]]+\]", "", line).strip()
            line = re.sub(r"\s+", " ", line)

            if len(line) < 25:
                continue

            line_norm = self._normalize_text(self._remove_leading_date(line))
            if line_norm in vistos_norm:
                continue

            vistos_norm.add(line_norm)
            score = self._event_score(line, year)
            eventos_pontuados.append((line, score))

        if not eventos_pontuados:
            return None

        eventos_pontuados.sort(key=lambda x: x[1], reverse=True)

        selecionados = []
        for evento, _score in eventos_pontuados:
            if any(self._is_too_similar_event(evento, ja_escolhido) for ja_escolhido in selecionados):
                continue
            selecionados.append(evento)
            if len(selecionados) >= limit:
                break

        if not selecionados:
            return None

        resposta = [f"Aqui estão alguns acontecimentos marcantes de {year}:"]
        for ev in selecionados:
            resposta.append(f"- {self._shorten_event_text(ev)}")

        return "\n".join(resposta)

    def _search_wikipedia(self, query: str) -> Optional[str]:
        try:
            built_query = self._build_search_query(query)
            logger.info("Wikipedia query: %s", built_query)

            query_norm = self._normalize_text(query)
            year = self._detect_year(query_norm)
            wants_events = self._is_event_query(query_norm) or self._is_bare_year_query(query_norm)

            if year and wants_events:
                try:
                    page = wikipedia.page(year, auto_suggest=False)
                    page_content = page.content if page else ""
                    event_lines = self._extract_event_lines_from_year_page(page_content, year)
                    formatted_events = self._format_year_events_response(year, event_lines, limit=5)

                    if formatted_events:
                        return formatted_events
                except wikipedia.exceptions.DisambiguationError:
                    pass
                except wikipedia.exceptions.PageError:
                    pass
                except Exception as e:
                    logger.warning("Erro na tentativa direta do ano %s: %s", year, e)

            results = wikipedia.search(built_query, results=10)
            if not results:
                return None

            title = self._pick_best_wikipedia_title(results, query)
            if not title:
                return None

            if year and wants_events:
                try:
                    page = wikipedia.page(title, auto_suggest=False)
                    page_content = page.content if page else ""
                    event_lines = self._extract_event_lines_from_year_page(page_content, year)
                    formatted_events = self._format_year_events_response(year, event_lines, limit=5)

                    if formatted_events:
                        return formatted_events
                except Exception as e:
                    logger.warning("Erro ao extrair eventos da página '%s': %s", title, e)

            summary = wikipedia.summary(title, sentences=3, auto_suggest=False)
            return summary.strip() if summary else None

        except wikipedia.exceptions.DisambiguationError as e:
            try:
                year = self._detect_year(query)
                chosen = None

                if year:
                    for option in e.options:
                        norm_option = self._normalize_text(option)
                        if norm_option == year or year in norm_option:
                            chosen = option
                            break

                if not chosen and e.options:
                    chosen = e.options[0]

                if chosen:
                    if year and (self._is_event_query(query) or self._is_bare_year_query(query)):
                        try:
                            page = wikipedia.page(chosen, auto_suggest=False)
                            page_content = page.content if page else ""
                            event_lines = self._extract_event_lines_from_year_page(page_content, year)
                            formatted_events = self._format_year_events_response(year, event_lines, limit=5)
                            if formatted_events:
                                return formatted_events
                        except Exception:
                            pass

                    summary = wikipedia.summary(chosen, sentences=3, auto_suggest=False)
                    return summary.strip() if summary else None
            except Exception:
                return None

        except wikipedia.exceptions.PageError:
            return None
        except Exception as e:
            logger.warning("Erro na Wikipedia: %s", e)
            return None

        return None

    def _search_internet(self, query: str) -> Optional[str]:
        if DDGS is None:
            logger.warning("Busca web indisponível: biblioteca DDGS não carregada.")
            return None

        try:
            query = self._build_search_query(query)

            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=3))

            if not results:
                return None

            first = results[0]
            title = str(first.get("title", "")).strip()
            body = str(first.get("body", "")).strip()

            parts = []
            if title:
                parts.append(title)
            if body:
                parts.append(body)

            final_text = "\n".join(parts).strip()
            return final_text if final_text else None

        except Exception as e:
            logger.warning("Erro na busca web: %s", e)
            return None

    def _save_interaction(
        self,
        user_msg: str,
        bot_response: str,
        intent: str = "desconhecida",
        confidence: float = 0.0,
        fallback_used: str = "nenhum"
    ):
        if self.mysql:
            self.mysql.save_interaction(
                user_msg=user_msg,
                bot_response=bot_response,
                intent=intent,
                confidence=confidence,
                fallback_used=fallback_used
            )

    def _default_fallback_response(self) -> str:
        respostas = [
            "Não entendi muito bem. Pode me explicar de outro jeito?",
            "Ainda não consegui identificar exatamente o que você quis dizer. Pode reformular?",
            "Não tenho certeza se entendi. Tente escrever de forma um pouco mais direta.",
            "Posso tentar ajudar, mas preciso que você reformule sua pergunta."
        ]
        return random.choice(respostas)

    def respond(self, message: str) -> str:
        return self.respond_with_details(message)["resposta"]

    def respond_with_details(self, message: str) -> dict:
        if not message or not message.strip():
            return {
                "resposta": "Digite uma mensagem válida.",
                "intent": "vazio",
                "confianca": 0.0,
                "fallback_usado": "entrada_vazia"
            }

        message = message.strip()
        response = None
        fallback_used = "nenhum"
        intent = "desconhecida"
        confidence = 0.0

        logger.info("Mensagem recebida: %s", message)

        direct_response = self._get_short_conversation_response(message)
        if direct_response:
            self._save_interaction(
                user_msg=message,
                bot_response=direct_response,
                intent="resposta_direta",
                confidence=1.0,
                fallback_used="regra_curta"
            )
            return {
                "resposta": direct_response,
                "intent": "resposta_direta",
                "confianca": 1.0,
                "fallback_usado": "regra_curta"
            }

        if self._is_bare_year_query(message):
            year = self._detect_year(message)
            response = (
                f"Posso ajudar com {year}, mas preciso de um pouco mais de contexto. "
                "Você quer saber sobre política, esportes, tecnologia, música, filmes ou acontecimentos gerais?"
            )
            fallback_used = "ano_sem_contexto"

            self._save_interaction(
                user_msg=message,
                bot_response=response,
                intent="consulta_ano",
                confidence=1.0,
                fallback_used=fallback_used
            )
            return {
                "resposta": response,
                "intent": "consulta_ano",
                "confianca": 1.0,
                "fallback_usado": fallback_used
            }

        factual = self._is_factual_query(message)
        predictions = self._predict_intent(message)

        if predictions:
            intent = predictions[0]["intent"]
            confidence = predictions[0]["probability"]

        if (
            predictions
            and intent in self.conversational_intents
            and confidence >= CONFIG["HIGH_CONFIDENCE_THRESHOLD"]
        ):
            response = self._get_response_from_intent(intent)
            if response:
                fallback_used = "modelo_conversacional"

        if not response and factual:
            wiki_response = self._search_wikipedia(message)
            if wiki_response:
                response = wiki_response
                fallback_used = "wikipedia"

        if not response and factual:
            web_response = self._search_internet(message)
            if web_response:
                response = web_response
                fallback_used = "internet"

        if not response and predictions:
            if intent != "desconhecida" and confidence >= CONFIG["HIGH_CONFIDENCE_THRESHOLD"]:
                response = self._get_response_from_intent(intent)
                if response:
                    fallback_used = "modelo"
            elif confidence >= CONFIG["ERROR_THRESHOLD"]:
                resposta_modelo = self._get_response_from_intent(intent)
                if resposta_modelo:
                    response = f"Talvez eu tenha entendido como {intent.replace('_', ' ')}. {resposta_modelo}"
                    fallback_used = "modelo_moderado"

        if not response:
            response = self._default_fallback_response()
            fallback_used = "desconhecida"

        self._save_interaction(
            user_msg=message,
            bot_response=response,
            intent=intent,
            confidence=confidence,
            fallback_used=fallback_used
        )

        return {
            "resposta": response,
            "intent": intent,
            "confianca": round(confidence, 4),
            "fallback_usado": fallback_used
        }

    def predict_intent(self, text: str, top_n: int = 1) -> List[Tuple[str, float]]:
        try:
            if not text or not text.strip():
                return []

            if self.model is None or self.embedding_model is None or not self.classes:
                logger.error("Modelo principal, embedding model ou classes não carregados.")
                return []

            vec = self.embedding_model.encode(
                [self._normalize_text(text)],
                convert_to_numpy=True,
                normalize_embeddings=True
            ).astype(np.float32)

            result = self.model.predict(vec, verbose=0)[0]

            intents_probs = [
                (self.classes[i], float(prob))
                for i, prob in enumerate(result)
                if float(prob) > 0.01
            ]
            intents_probs.sort(key=lambda x: x[1], reverse=True)
            return intents_probs[:top_n]

        except Exception as e:
            logger.error("Erro em predict_intent: %s", e)
            return []


chatbot = ChatBot()


def responder(msg: str) -> str:
    return chatbot.respond(msg)


if __name__ == "__main__":
    print("Chatbot iniciado. Digite 'sair' para encerrar.\n")
    while True:
        mensagem = input("Você: ").strip()
        if mensagem.lower() in ["sair", "exit", "quit"]:
            print("Encerrando chatbot...")
            break

        resposta = responder(mensagem)
        print(f"Bot: {resposta}\n")