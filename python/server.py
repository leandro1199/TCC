import logging
import os
import re
from pathlib import Path
import base64

import bcrypt
import cv2
import mysql.connector
import numpy as np
from deepface import DeepFace
from flask import Flask, jsonify, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash

try:
    from chatbot import chatbot
except Exception as e:
    chatbot = None
    print(f"Erro ao importar chatbot: {e}")

BASE_DIR = Path(__file__).resolve().parent.parent

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
    static_folder=str(BASE_DIR / "static")
)

app.config["SECRET_KEY"] = os.getenv("SECRET_KEY", "GIGIOYURILELE")
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = False

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def conectar_bd():
    return mysql.connector.connect(
        host=os.getenv("DB_HOST", "localhost"),
        user=os.getenv("DB_USER", "root"),
        password=os.getenv("DB_PASSWORD", "1011"),
        port=int(os.getenv("DB_PORT", 3308)),
        database=os.getenv("DB_NAME", "chatbot_db"),
        connection_timeout=5
    )


def coluna_existe(cursor, tabela: str, coluna: str) -> bool:
    cursor.execute(f"SHOW COLUMNS FROM {tabela} LIKE %s", (coluna,))
    return cursor.fetchone() is not None


def criar_tabelas():
    conexao = None
    cursor = None

    try:
        conexao = conectar_bd()
        cursor = conexao.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS usuarios (
                id INT AUTO_INCREMENT PRIMARY KEY,
                nome VARCHAR(100) NOT NULL,
                email VARCHAR(150) NOT NULL UNIQUE,
                senha VARCHAR(255) NOT NULL
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS interacoes (
                id INT AUTO_INCREMENT PRIMARY KEY,
                pergunta_usuario TEXT NOT NULL,
                resposta_bot TEXT NOT NULL,
                intent_detectada VARCHAR(100) DEFAULT 'desconhecida',
                confianca DECIMAL(7,6) DEFAULT 0.000000
            )
        """)

        if not coluna_existe(cursor, "interacoes", "fallback_usado"):
            cursor.execute("""
                ALTER TABLE interacoes
                ADD COLUMN fallback_usado VARCHAR(50) DEFAULT 'nenhum'
            """)

        if not coluna_existe(cursor, "interacoes", "criado_em") and not coluna_existe(cursor, "interacoes", "data_hora"):
            cursor.execute("""
                ALTER TABLE interacoes
                ADD COLUMN criado_em TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            """)

        conexao.commit()
        logger.info("Banco inicializado com sucesso.")

    except Exception as e:
        logger.exception("Falha ao criar tabelas: %s", e)
        raise

    finally:
        if cursor:
            cursor.close()
        if conexao:
            conexao.close()


try:
    criar_tabelas()
except Exception as e:
    logger.exception("Falha ao inicializar banco: %s", e)


def email_valido(email: str) -> bool:
    return bool(email and re.match(r"^[^@]+@[^@]+\.[^@]+$", email))


def usuario_logado() -> bool:
    return "usuario_id" in session


def normalizar_json(obj):
    if isinstance(obj, dict):
        return {str(k): normalizar_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [normalizar_json(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


@app.route("/")
def index():
    return render_template("aaaa.html")


@app.route("/entrar", methods=["GET"])
def entrar():
    return render_template("entrar.html")


@app.route("/cadastro", methods=["GET"])
def pagina_cadastro():
    return render_template("cadastro.html")


@app.route("/webcam")
def webcam():
    if "usuario_id" not in session:
        return redirect(url_for("entrar"))
    return render_template("webcam.html", nome=session.get("usuario_nome"))


@app.route("/cadastro", methods=["POST"])
def cadastro():
    conexao = None
    cursor = None

    nome = request.form.get("nome", "").strip()
    email = request.form.get("email", "").strip().lower()
    senha = request.form.get("senha", "").strip()

    if not nome or not email or not senha:
        return "Todos os campos são obrigatórios.", 400

    if not email_valido(email):
        return "Email inválido.", 400

    if len(senha) < 8:
        return "A senha deve ter pelo menos 8 caracteres.", 400

    try:
        senha_hash = bcrypt.hashpw(
            senha.encode("utf-8"),
            bcrypt.gensalt()
        ).decode("utf-8")

        conexao = conectar_bd()
        cursor = conexao.cursor()

        cursor.execute("SELECT id FROM usuarios WHERE email = %s", (email,))
        if cursor.fetchone():
            return "Email já cadastrado.", 409

        cursor.execute(
            "INSERT INTO usuarios (nome, email, senha) VALUES (%s, %s, %s)",
            (nome, email, senha_hash)
        )
        conexao.commit()

        logger.info("Usuário cadastrado com sucesso: %s", email)
        return redirect(url_for("entrar"))

    except Exception as e:
        logger.exception("Erro no cadastro: %s", e)
        return "Erro interno ao cadastrar usuário.", 500

    finally:
        if cursor:
            cursor.close()
        if conexao:
            conexao.close()


@app.route("/login", methods=["POST"])
def login():
    conexao = None
    cursor = None

    email = request.form.get("email", "").strip().lower()
    senha = request.form.get("senha", "").strip()

    if not email or not senha:
        return render_template(
            "entrar.html",
            erro_login="Informe email e senha.",
            email_digitado=email
        ), 400

    try:
        conexao = conectar_bd()
        cursor = conexao.cursor()

        cursor.execute(
            "SELECT id, nome, email, senha FROM usuarios WHERE email = %s",
            (email,)
        )
        usuario = cursor.fetchone()

        if not usuario:
            logger.info("Login falhou: usuário não encontrado (%s)", email)
            return render_template(
                "entrar.html",
                erro_login="Email ou senha inválidos.",
                email_digitado=email
            ), 401

        usuario_id, usuario_nome, usuario_email, senha_salva = usuario
        senha_ok = False
        formato_detectado = "desconhecido"

        try:
            if senha_salva and senha_salva.startswith("$2"):
                senha_ok = bcrypt.checkpw(
                    senha.encode("utf-8"),
                    senha_salva.encode("utf-8")
                )
                formato_detectado = "bcrypt"
        except Exception as e:
            logger.warning("Falha ao validar bcrypt para %s: %s", email, e)

        if not senha_ok:
            try:
                if senha_salva and (
                    senha_salva.startswith("pbkdf2:") or
                    senha_salva.startswith("scrypt:") or
                    ":" in senha_salva
                ):
                    if check_password_hash(senha_salva, senha):
                        senha_ok = True
                        formato_detectado = "werkzeug"

                        novo_hash = bcrypt.hashpw(
                            senha.encode("utf-8"),
                            bcrypt.gensalt()
                        ).decode("utf-8")

                        cursor.execute(
                            "UPDATE usuarios SET senha = %s WHERE id = %s",
                            (novo_hash, usuario_id)
                        )
                        conexao.commit()

                        logger.info("Hash migrado de werkzeug para bcrypt: %s", email)
            except Exception as e:
                logger.warning("Falha ao validar werkzeug para %s: %s", email, e)

        if not senha_ok:
            if senha_salva == senha:
                senha_ok = True
                formato_detectado = "texto_puro"

                novo_hash = bcrypt.hashpw(
                    senha.encode("utf-8"),
                    bcrypt.gensalt()
                ).decode("utf-8")

                cursor.execute(
                    "UPDATE usuarios SET senha = %s WHERE id = %s",
                    (novo_hash, usuario_id)
                )
                conexao.commit()

                logger.info("Senha legada migrada para bcrypt: %s", email)

        if not senha_ok:
            logger.info("Login inválido para %s", email)
            return render_template(
                "entrar.html",
                erro_login="Email ou senha inválidos.",
                email_digitado=email
            ), 401

        session["usuario_id"] = usuario_id
        session["usuario_nome"] = usuario_nome

        logger.info("Login OK para %s (formato=%s)", email, formato_detectado)
        return redirect(url_for("home"))

    except Exception as e:
        logger.exception("Erro no login: %s", e)
        return render_template(
            "entrar.html",
            erro_login="Erro interno ao realizar login.",
            email_digitado=email
        ), 500

    finally:
        if cursor:
            cursor.close()
        if conexao:
            conexao.close()


@app.route("/home")
def home():
    if not usuario_logado():
        return redirect(url_for("entrar"))

    return render_template("home.html", nome=session["usuario_nome"])


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("index"))


@app.route("/chat", methods=["POST"])
def chat():
    try:
        if not request.is_json:
            return jsonify({"resposta": "Requisição deve ser JSON."}), 400

        if not usuario_logado():
            return jsonify({"resposta": "Usuário não autenticado."}), 401

        if chatbot is None:
            return jsonify({"resposta": "Chatbot indisponível no momento."}), 503

        dados = request.get_json(silent=True) or {}
        user_msg = str(dados.get("mensagem", "")).strip()

        if not user_msg:
            return jsonify({"resposta": "Digite uma mensagem válida."}), 400

        resposta = chatbot.respond(user_msg)
        return jsonify({"resposta": resposta}), 200

    except Exception as e:
        logger.exception("Erro na rota /chat: %s", e)
        return jsonify({"resposta": "Ocorreu um erro interno ao processar sua mensagem."}), 500


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200


@app.route("/analisar_emocao", methods=["POST"])
def analisar_emocao():
    try:
        if not usuario_logado():
            return jsonify({"erro": "Usuário não autenticado."}), 401

        dados = request.get_json(silent=True) or {}
        imagem_base64 = dados.get("imagem", "").strip()

        if "," not in imagem_base64:
            return jsonify({"erro": "Formato de imagem inválido."}), 400

        # 1. DECODIFICAÇÃO
        _, encoded = imagem_base64.split(",", 1)
        imagem_bytes = base64.b64decode(encoded)
        imagem_np = np.frombuffer(imagem_bytes, np.uint8)
        frame = cv2.imdecode(imagem_np, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({"erro": "Falha ao decodificar imagem."}), 400

        # 2. PRÉ-PROCESSAMENTO (Melhoria de Contraste)
        # O CLAHE ajuda o modelo a ver detalhes da expressão em ambientes mal iluminados
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        res_clahe = clahe.apply(gray)
        frame_processado = cv2.cvtColor(res_clahe, cv2.COLOR_GRAY2BGR)

        # 3. ANÁLISE DEEPFACE OTIMIZADA
        # Alteramos o detector_backend para 'retinaface' (mais preciso) ou 'mediapipe' (mais rápido)
        # 'align=True' garante que o rosto seja endireitado antes da análise
        try:
            resultados = DeepFace.analyze(
                img_path=frame_processado,
                actions=["emotion"],
                enforce_detection=True,      # Agora forçamos a detecção para evitar falsos positivos
                detector_backend="retinaface", # Melhora drástica na precisão vs OpenCV
                align=True,                    # Alinha olhos/boca para melhor leitura
                silent=True
            )
        except ValueError:
            # Caso o rosto não seja detectado com 'enforce_detection=True'
            return jsonify({"erro": "Rosto não detectado. Posicione-se melhor."}), 404

        if isinstance(resultados, list):
            resultado = resultados[0]

        # 4. FILTRAGEM DE CONFIANÇA
        emocoes = resultado.get("emotion", {})
        emocao_dominante = resultado.get("dominant_emotion")
        confianca_dominante = emocoes.get(emocao_dominante, 0)

        # Se a confiança for muito baixa (ex: < 30%), tratamos como incerto
        if confianca_dominante < 30:
             emocao_dominante = "incerta"

        payload = {
            "emocao": emocao_dominante,
            "confianca": round(float(confianca_dominante), 2),
            "todas_emocoes": {k: round(float(v), 2) for k, v in emocoes.items()},
            "box": resultado.get("region") # Útil para desenhar o quadrado no front-end
        }

        return jsonify(normalizar_json(payload)), 200

    except Exception as e:
        logger.exception("Erro na rota /analisar_emocao: %s", e)
        return jsonify({"erro": "Erro interno no processamento facial."}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)