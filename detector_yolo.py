"""Inferência e visualização dos modelos YOLO da maquete."""

from dataclasses import dataclass
from pathlib import Path


ROTULOS = {
    "normal": ("Homem", (80, 220, 80)),
    "zumbi": ("Zumbi", (60, 80, 255)),
}
PESO_PESSOAS = Path(__file__).with_name("yolov8n.pt")


@dataclass(frozen=True)
class Deteccao:
    caixa: tuple[float, float, float, float]
    classe: str
    confianca: float


def recorte_quadrado(frame, caixa):
    import cv2

    x1, y1, x2, y2 = caixa
    recorte = frame[y1:y2, x1:x2]
    altura, largura = recorte.shape[:2]
    lado = max(altura, largura)
    topo = (lado - altura) // 2
    esquerda = (lado - largura) // 2
    # A classificação YOLO recorta imagens retangulares no centro.
    # As bordas preservam o objeto inteiro sem incluir regiões de outra caixa.
    return cv2.copyMakeBorder(
        recorte, topo, lado - altura - topo, esquerda, lado - largura - esquerda,
        cv2.BORDER_CONSTANT, value=(114, 114, 114),
    )


class DetectorYOLO:
    def __init__(self, caminho, confianca, imgsz):
        if caminho.suffix.lower() != ".pt":
            raise ValueError("O detector YOLO espera um arquivo de pesos .pt.")
        if not caminho.is_file():
            raise FileNotFoundError(f"Pesos YOLO não encontrados em {caminho}. Use o best.pt do seu treino.")
        try:
            from ultralytics import YOLO
        except ImportError as erro:
            raise ImportError("O modo detectar requer ultralytics. Veja a instalação no README.") from erro

        self.modelo = YOLO(str(caminho))
        self.tarefa = self.modelo.task
        if self.tarefa not in ("detect", "classify"):
            raise ValueError("Use pesos YOLO treinados em detecção ou classificação.")
        self.classes = {
            indice: "normal" if nome.casefold() == "pessoa" else nome.casefold()
            for indice, nome in self.modelo.names.items()
        }
        if (len(self.classes) != len(ROTULOS)
                or set(self.classes.values()) != ROTULOS.keys()):
            raise ValueError("Use um YOLO treinado com as classes normal (ou pessoa) e zumbi.")
        self.confianca = confianca
        self.imgsz = imgsz if imgsz is not None else (224 if self.tarefa == "classify" else 416)
        self.localizador = None

    def detectar(self, frame):
        if self.tarefa == "classify":
            return self.detectar_pessoas(frame)

        resultado = self.modelo.predict(
            frame, conf=self.confianca, imgsz=self.imgsz, verbose=False,
        )[0]
        caixas = resultado.boxes
        return [
            Deteccao(tuple(xyxy), self.classes[int(classe)], confianca)
            for xyxy, classe, confianca in zip(caixas.xyxy.tolist(), caixas.cls.tolist(), caixas.conf.tolist())
        ]

    def classificar(self, frame):
        probabilidades = self.modelo.predict(frame, imgsz=self.imgsz, verbose=False)[0].probs
        return self.classes[probabilidades.top1], float(probabilidades.top1conf)

    def detectar_pessoas(self, frame):
        if self.localizador is None:
            from ultralytics import YOLO

            try:
                self.localizador = YOLO(str(PESO_PESSOAS))
            except FileNotFoundError as erro:
                raise FileNotFoundError(
                    "Não foi possível obter yolov8n.pt para localizar pessoas. Veja o README."
                ) from erro

        # No YOLOv8n treinado em COCO, o índice 0 corresponde a person.
        resultado = self.localizador.predict(frame, classes=[0], conf=.35, imgsz=416, verbose=False)[0]
        altura, largura = frame.shape[:2]
        caixas = []
        for caixa in resultado.boxes.xyxy.tolist():
            x1, y1, x2, y2 = map(round, caixa)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(largura, x2), min(altura, y2)
            if x1 < x2 and y1 < y2:
                caixas.append((x1, y1, x2, y2))

        deteccoes = []
        for caixa in caixas:
            # Com um único alvo, mantenha o contexto do quadro usado no treino.
            imagem = frame if len(caixas) == 1 else recorte_quadrado(frame, caixa)
            classe, confianca = self.classificar(imagem)
            if confianca >= self.confianca:
                deteccoes.append(Deteccao(caixa, classe, confianca))
        return deteccoes


def desenhar_deteccoes(preview, deteccoes):
    """Desenha coordenadas do quadro original sobre a prévia espelhada."""
    import cv2

    altura, largura = preview.shape[:2]
    fonte = cv2.FONT_HERSHEY_SIMPLEX
    for deteccao in deteccoes:
        x1, y1, x2, y2 = deteccao.caixa
        esquerda = max(0, round(largura - x2))
        direita = min(largura - 1, round(largura - x1) - 1)
        topo = max(0, round(y1))
        base = min(altura - 1, round(y2) - 1)
        if esquerda > direita or topo > base:
            continue

        rotulo, cor = ROTULOS[deteccao.classe]
        texto = f"{rotulo} {deteccao.confianca:.0%}"
        (largura_texto, altura_texto), linha_base = cv2.getTextSize(texto, fonte, .6, 1)
        altura_rotulo = altura_texto + linha_base + 6
        y_rotulo = max(0, topo - altura_rotulo)
        x_rotulo = min(esquerda, max(0, largura - largura_texto - 8))
        cv2.rectangle(preview, (esquerda, topo), (direita, base), cor, 2)
        cv2.rectangle(
            preview, (x_rotulo, y_rotulo), (x_rotulo + largura_texto + 7, y_rotulo + altura_rotulo), cor, -1,
        )
        cv2.putText(preview, texto, (x_rotulo + 4, y_rotulo + altura_texto + 3),
                    fonte, .6, (0, 0, 0), 1, cv2.LINE_AA)
