"""Captura, treinamento e reconhecimento do boneco de zumbi."""
import argparse
from pathlib import Path
import time
import uuid

BASE = Path(__file__).resolve().parent
CLASSES = ("zumbi", "normal", "vazio")
PASTA_MODELO = BASE / "converted_tflite"


def camera(indice):
    import cv2
    origem = int(indice) if str(indice).isdigit() else indice
    if isinstance(origem, str) and origem.startswith("/dev/video"):
        cap = cv2.VideoCapture(origem, cv2.CAP_V4L2)
    else:
        cap = cv2.VideoCapture(origem)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Nao foi possivel abrir a camera {indice}. Confira a origem e se o scrcpy esta ativo.")
    print(f"Camera selecionada: {indice}")
    return cap


def configurar_preview(cap, janela):
    import cv2

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cv2.namedWindow(janela, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.setWindowProperty(janela, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)


def capturar(args):
    import cv2
    pasta = BASE / "dados" / args.classe
    pasta.mkdir(parents=True, exist_ok=True)
    cap = camera(args.camera)
    quantidade = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Falha ao ler a camera.")
            preview = frame.copy()
            cv2.putText(preview, f"{args.classe}: {quantidade} | ESPACO: foto | Q: sair",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 255, 0), 2)
            cv2.imshow("Captura", preview)
            tecla = cv2.waitKey(1) & 0xFF
            if tecla == ord("q"):
                break
            if tecla == 32:
                destino = pasta / f"{uuid.uuid4().hex}.jpg"
                if not cv2.imwrite(str(destino), frame):
                    raise RuntimeError(f"Nao foi possivel salvar {destino}")
                quantidade += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()


def carregar_classes(rotulos):
    """Preserva a ordem da exportacao e normaliza os nomes conhecidos."""
    classes = []
    for linha in Path(rotulos).read_text(encoding="utf-8-sig").splitlines():
        partes = linha.strip().split(maxsplit=1)
        if not partes:
            continue
        nome = partes[1] if partes[0].isdigit() and len(partes) == 2 else linha.strip()
        nome = nome.casefold()
        classes.append("normal" if nome == "pessoa" else nome)
    if (len(classes) < 2 or len(set(classes)) != len(classes)
            or "zumbi" not in classes or not set(classes).issubset(CLASSES)):
        raise ValueError("labels.txt deve conter Zumbi e Normal/Pessoa e/ou Vazio, sem duplicatas.")
    return classes


class Modelo:
    """Modelo float32 de imagens exportado pelo Teachable Machine."""

    def __init__(self, caminho, rotulos):
        import numpy as np
        import tensorflow as tf
        self.np = np
        self.classes = carregar_classes(rotulos)
        self.rede = tf.lite.Interpreter(model_path=str(caminho), num_threads=2)
        self.rede.allocate_tensors()
        entradas, saidas = self.rede.get_input_details(), self.rede.get_output_details()
        if len(entradas) != 1 or len(saidas) != 1:
            raise ValueError("Exporte um modelo de classificacao de imagens.")
        self.entrada, self.saida = entradas[0], saidas[0]
        forma = self.entrada["shape"]
        if len(forma) != 4 or forma[0] != 1 or forma[3] != 3:
            raise ValueError("Entrada esperada: uma imagem RGB.")
        if self.entrada["dtype"] != np.float32 or self.saida["dtype"] != np.float32:
            raise ValueError("Exporte TensorFlow Lite no formato Floating point (float32).")
        if tuple(self.saida["shape"]) != (1, len(self.classes)):
            raise ValueError("O numero de saidas do modelo deve corresponder ao labels.txt.")
        self.tamanho = (int(forma[2]), int(forma[1]))

    def prever(self, imagem):
        from PIL import Image, ImageOps
        np = self.np
        imagem = ImageOps.fit(imagem.convert("RGB"), self.tamanho, Image.Resampling.LANCZOS)
        tensor = (np.asarray(imagem, dtype=np.float32) / 127.5 - 1.0)[None, ...]
        self.rede.set_tensor(self.entrada["index"], tensor)
        self.rede.invoke()
        valores = self.rede.get_tensor(self.saida["index"])[0]
        if not np.all(np.isfinite(valores)) or np.any(valores < 0) or np.any(valores > 1):
            raise ValueError("Saida do modelo nao contem probabilidades validas.")
        indice = int(np.argmax(valores))
        return self.classes[indice], float(valores[indice])


def decisao(classe, confianca, limiar):
    return "Z" if classe == "zumbi" and confianca >= limiar else "N"


def avaliar(args):
    import json
    from PIL import Image
    modelo = Modelo(args.modelo, args.rotulos)
    classes = modelo.classes
    matriz = [[0] * len(classes) for _ in classes]
    matriz_decisao = [[0] * 2 for _ in range(2)]
    totais = {}
    for i, classe in enumerate(classes):
        fotos = sorted(p for p in (args.dados / classe).glob("*")
                       if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        if len(fotos) < 20:
            raise ValueError(f"Separe pelo menos 20 imagens novas em {args.dados / classe}.")
        totais[classe] = len(fotos)
        for foto in fotos:
            with Image.open(foto) as imagem:
                prevista, confianca = modelo.prever(imagem)
            matriz[i][classes.index(prevista)] += 1
            matriz_decisao[int(classe == "zumbi")][int(decisao(prevista, confianca, args.confianca) == "Z")] += 1
    resultado = {"classes": classes, "totais": totais,
                 "acuracia": sum(matriz[i][i] for i in range(len(classes))) / sum(totais.values()),
                 "matriz_confusao_real_por_prevista": matriz,
                 "limiar": args.confianca,
                 "matriz_decisao_real_por_prevista_N_Z": matriz_decisao}
    args.relatorio.write_text(json.dumps(resultado, indent=2), encoding="utf-8")
    print(json.dumps(resultado, indent=2))


def localizar(imagem, modelo, limiar):
    """Procura a classe em recortes sobrepostos de diferentes tamanhos."""
    largura, altura = imagem.size
    melhor = None
    for escala in (.40, .65, .90):
        lado = max(1, round(min(largura, altura) * escala))
        passo = max(1, lado // 2)
        colunas = (largura - lado + passo - 1) // passo
        linhas = (altura - lado + passo - 1) // passo
        for linha in range(linhas + 1):
            y = round(linha * (altura - lado) / max(1, linhas))
            for coluna in range(colunas + 1):
                x = round(coluna * (largura - lado) / max(1, colunas))
                caixa = (x, y, x + lado, y + lado)
                classe, confianca = modelo.prever(imagem.crop(caixa))
                if classe in ("normal", "zumbi") and confianca >= limiar:
                    if melhor is None or confianca > melhor[1]:
                        melhor = classe, confianca, caixa
    return melhor


def localizar_frame(frame, modelo, limiar):
    import cv2
    from PIL import Image

    imagem = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    return localizar(imagem, modelo, limiar)


def executar(args):
    from concurrent.futures import ThreadPoolExecutor

    import cv2
    import serial
    from PIL import Image
    modelo = Modelo(args.modelo, args.rotulos)
    cap = camera(args.camera)
    conexao = None
    buffer = b""
    texto = "Analisando camera..." if args.sem_arduino else "Aguardando ANALISAR do Arduino..."
    janela = "Torre anti-zumbi"
    rotulos_preview = {"normal": ("Homem", (80, 220, 80)), "zumbi": ("Zumbi", (60, 80, 255))}
    destaque = None
    tamanho_destaque = None
    inferencia = None
    executor = ThreadPoolExecutor(max_workers=1) if args.sem_arduino else None
    try:
        configurar_preview(cap, janela)
        if not args.sem_arduino:
            conexao = serial.Serial(args.porta, 9600, timeout=0, write_timeout=1)
            time.sleep(2)
            conexao.reset_input_buffer()
        while True:
            analisar = args.sem_arduino
            if conexao:
                buffer += conexao.read(conexao.in_waiting)
                while b"\n" in buffer:
                    linha, buffer = buffer.split(b"\n", 1)
                    if linha.strip() == b"ANALISAR":
                        analisar = True
                    elif linha.strip() == b"LONGE":
                        analisar = False
                        destaque = None
                        texto = "Aguardando aproximacao (< 200 cm)..."
                buffer = buffer[-128:]
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Falha ao ler a camera.")
            if executor is not None:
                if inferencia is not None and inferencia.done():
                    destaque = inferencia.result()
                    tamanho_destaque = tamanho_inferencia
                    texto = "" if destaque else "Nenhuma regiao acima do limiar de confianca"
                    inferencia = None
                if inferencia is None:
                    tamanho_inferencia = frame.shape[:2]
                    inferencia = executor.submit(localizar_frame, frame, modelo, args.confianca)
            elif analisar:
                imagem = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                classe, confianca = modelo.prever(imagem)
                resposta = decisao(classe, confianca, args.confianca)
                conexao.write((resposta + "\n").encode("ascii"))
                texto = f"{classe}: {confianca:.0%} | resposta: {resposta}"
                destaque = localizar(imagem, modelo, args.confianca)
                tamanho_destaque = frame.shape[:2]
            preview = cv2.flip(frame, 1)
            if destaque and tamanho_destaque == preview.shape[:2]:
                classe, confianca, (x1, y1, x2, y2) = destaque
                rotulo, cor = rotulos_preview[classe]
                largura = preview.shape[1]
                esquerda, direita = largura - x2, largura - x1 - 1
                cv2.rectangle(preview, (esquerda, y1), (direita, y2 - 1), cor, 3)
                cv2.putText(preview, f"{rotulo} {confianca:.0%}", (esquerda, max(24, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, .85, cor, 2)
            if texto:
                cv2.putText(preview, texto, (10, preview.shape[0] - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
            cv2.imshow(janela, preview)
            if cv2.waitKey(1) & 0xFF in (27, ord("q"), ord("Q")):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if executor is not None:
            executor.shutdown(cancel_futures=True)
        if conexao:
            try:
                conexao.write(b"N\n")
            finally:
                conexao.close()


def detectar(args):
    from concurrent.futures import ThreadPoolExecutor

    import cv2

    from detector_yolo import DetectorYOLO, desenhar_deteccoes

    detector = DetectorYOLO(args.modelo, args.confianca, args.imgsz)
    cap = camera(args.camera)
    janela = "Detector de zumbis e pessoas"
    inferencia = None
    resultado = None
    tamanho_resultado = None
    conexao = None
    buffer = b""
    pedido = None
    pedido_inferencia = None
    with ThreadPoolExecutor(max_workers=1) as executor:
        try:
            configurar_preview(cap, janela)
            if args.porta:
                import serial

                conexao = serial.Serial(args.porta, 9600, timeout=0, write_timeout=1)
            while True:
                if conexao is not None:
                    buffer += conexao.read(conexao.in_waiting)
                    while b"\n" in buffer:
                        linha, buffer = buffer.split(b"\n", 1)
                        if linha.strip() == b"ANALISAR":
                            pedido = time.monotonic()
                        elif linha.strip() == b"LONGE":
                            pedido = None
                    buffer = buffer[-128:]
                    if pedido is not None and time.monotonic() - pedido >= 1.25:
                        conexao.write(b"N\n")
                        pedido = None

                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError("Falha ao ler a camera.")

                if inferencia is not None and inferencia.done():
                    resultado = inferencia.result()
                    tamanho_resultado = tamanho_inferencia
                    if pedido is not None and pedido == pedido_inferencia:
                        zumbi = any(decisao(d.classe, d.confianca, .80) == "Z" for d in resultado)
                        resposta = b"Z\n" if zumbi and time.monotonic() - pedido < 1.25 else b"N\n"
                        conexao.write(resposta)
                        pedido = None
                    inferencia = None
                # Enquanto a IA estiver ocupada, os quadros seguintes servem só para exibição.
                if inferencia is None:
                    tamanho_inferencia = frame.shape[:2]
                    pedido_inferencia = pedido
                    inferencia = executor.submit(detector.detectar, frame.copy())

                preview = cv2.flip(frame, 1)
                if tamanho_resultado == preview.shape[:2]:
                    desenhar_deteccoes(preview, resultado)
                cv2.imshow(janela, preview)
                if cv2.waitKey(1) & 0xFF in (27, ord("q"), ord("Q")):
                    break
        finally:
            if conexao is not None:
                conexao.close()
            cap.release()
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    comandos = parser.add_subparsers(dest="comando", required=True)
    captura = comandos.add_parser("capturar", help="Tirar fotos com ESPACO")
    captura.add_argument("classe", choices=CLASSES)
    captura.add_argument("--camera", default="0", help="Indice ou caminho, como /dev/video10")
    captura.set_defaults(func=capturar)
    executar_parser = comandos.add_parser("executar", help="Responder ao Arduino pela camera")
    executar_parser.add_argument("--porta", default="COM3")
    executar_parser.add_argument("--camera", default="0", help="Indice ou caminho, como /dev/video10")
    executar_parser.add_argument("--sem-arduino", action="store_true")
    executar_parser.set_defaults(func=executar)
    detectar_parser = comandos.add_parser("detectar", help="Usar um modelo YOLO na webcam")
    detectar_parser.add_argument("--camera", default="0", help="Indice ou caminho, como /dev/video10")
    detectar_parser.add_argument("--porta", help="Porta serial do Arduino, como /dev/ttyUSB0")
    detectar_parser.add_argument("--modelo", type=Path, default=BASE / "best.pt", help="Pesos YOLO (padrão: best.pt na raiz)")
    detectar_parser.add_argument("--confianca", type=float, default=.35, help="Limiar de confiança (padrão: 0.35)")
    detectar_parser.add_argument("--imgsz", type=int, help="Tamanho usado na inferência (detecção: 416, classificação: 224)")
    detectar_parser.set_defaults(func=detectar)
    avaliacao = comandos.add_parser("avaliar", help="Avaliar imagens novas, separadas do treino")
    avaliacao.add_argument("--dados", type=Path, default=BASE / "testes")
    avaliacao.add_argument("--relatorio", type=Path, default=BASE / "avaliacao.json")
    avaliacao.set_defaults(func=avaliar)
    for comando in (executar_parser, avaliacao):
        comando.add_argument("--modelo", type=Path, default=PASTA_MODELO / "model_unquant.tflite")
        comando.add_argument("--rotulos", type=Path, default=PASTA_MODELO / "labels.txt")
        comando.add_argument("--confianca", type=float, default=.80)
    args = parser.parse_args()
    if hasattr(args, "confianca"):
        if not 0 < args.confianca <= 1:
            parser.error("Use confianca maior que 0 e ate 1.")
    if args.comando == "detectar" and args.imgsz is not None and args.imgsz <= 0:
        detectar_parser.error("Use imgsz maior que zero.")
    try:
        args.func(args)
    except (RuntimeError, ValueError, OSError, ImportError) as erro:
        parser.exit(1, f"Erro: {erro}\n")
    except KeyboardInterrupt:
        print("\nEncerrado.")


if __name__ == "__main__":
    main()
