from concurrent.futures import Future
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from detector_yolo import Deteccao, DetectorYOLO, ROTULOS, desenhar_deteccoes
from projeto import detectar


ZUMBI = Deteccao((10, 30, 30, 70), "zumbi", .9)
OUTRO_ZUMBI = Deteccao((55, 30, 75, 70), "zumbi", .8)
HOMEM = Deteccao((55, 30, 75, 70), "normal", .8)


class TestDetectorYOLO(unittest.TestCase):
    def test_peso_ausente_falha_antes_de_abrir_a_camera(self):
        with TemporaryDirectory() as pasta, patch("projeto.camera") as camera:
            args = SimpleNamespace(modelo=Path(pasta) / "best.pt", confianca=.35, imgsz=416, camera="0", porta=None)
            with self.assertRaisesRegex(FileNotFoundError, "Pesos YOLO não encontrados"):
                detectar(args)
            camera.assert_not_called()

    def test_rejeita_classes_incompativeis(self):
        modelo = SimpleNamespace(task="detect", names={0: "person", 1: "car"})
        with TemporaryDirectory() as pasta, patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=Mock(return_value=modelo))}):
            peso = Path(pasta) / "best.pt"
            peso.touch()
            with self.assertRaisesRegex(ValueError, "normal.*zumbi"):
                DetectorYOLO(peso, .35, 416)

    def test_classifica_cada_pessoa_localizada_e_preserva_as_caixas(self):
        modelo = SimpleNamespace(
            task="classify", names={0: "pessoa", 1: "zumbi"},
            predict=Mock(side_effect=[
                [SimpleNamespace(probs=SimpleNamespace(top1=0, top1conf=.9))],
                [SimpleNamespace(probs=SimpleNamespace(top1=1, top1conf=.8))],
                [SimpleNamespace(probs=SimpleNamespace(top1=1, top1conf=.99))],
            ]),
        )
        caixas = SimpleNamespace(xyxy=np.array([[-3, 30, 30, 70], [55, 30, 75, 70], [85, 30, 85, 70]]))
        localizador = SimpleNamespace(predict=Mock(return_value=[SimpleNamespace(boxes=caixas)]))
        modulo = SimpleNamespace(YOLO=Mock(side_effect=[modelo, localizador]))
        with TemporaryDirectory() as pasta, patch.dict(sys.modules, {"ultralytics": modulo}):
            peso = Path(pasta) / "best.pt"
            peso.touch()
            detector = DetectorYOLO(peso, .35, None)
            frame = np.zeros((80, 100, 3), dtype=np.uint8)
            frame[30:70, 55:75] = 255
            self.assertEqual(
                detector.detectar(frame),
                [Deteccao((0, 30, 30, 70), "normal", .9), OUTRO_ZUMBI],
            )
            localizador.predict.assert_called_once_with(frame, classes=[0], conf=.35, imgsz=416, verbose=False)
            primeira, segunda = modelo.predict.call_args_list
            self.assertEqual(primeira.args[0].shape, (40, 40, 3))
            np.testing.assert_array_equal(primeira.args[0][:, 5:35], frame[30:70, :30])
            self.assertEqual(segunda.args[0].shape, (40, 40, 3))
            np.testing.assert_array_equal(segunda.args[0][:, 10:30], frame[30:70, 55:75])
            self.assertTrue(np.all(segunda.args[0][:, :10] == 114))
            self.assertTrue(np.all(segunda.args[0][:, 30:] == 114))
            self.assertEqual(primeira.kwargs["imgsz"], 224)
            caixas.xyxy = np.array([[55, 30, 75, 70]])
            self.assertEqual(detector.detectar(frame), [Deteccao(HOMEM.caixa, "zumbi", .99)])
            self.assertIs(modelo.predict.call_args.args[0], frame)
            caixas.xyxy = np.empty((0, 4))
            self.assertEqual(detector.detectar(frame), [])
            self.assertEqual(modulo.YOLO.call_count, 2)

    def test_preserva_varias_caixas_da_mesma_classe(self):
        caixas = SimpleNamespace(
            xyxy=np.array([ZUMBI.caixa, OUTRO_ZUMBI.caixa, HOMEM.caixa]),
            cls=np.array([1, 1, 0]),
            conf=np.array([.9, .8, .8]),
        )
        modelo = SimpleNamespace(
            task="detect", names={0: "normal", 1: "zumbi"},
            predict=Mock(return_value=[SimpleNamespace(boxes=caixas)]),
        )
        with TemporaryDirectory() as pasta, patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=Mock(return_value=modelo))}):
            peso = Path(pasta) / "best.pt"
            peso.touch()
            detector = DetectorYOLO(peso, .45, 320)
            frame = np.zeros((80, 100, 3), dtype=np.uint8)
            self.assertEqual(detector.detectar(frame), [ZUMBI, OUTRO_ZUMBI, HOMEM])
            modelo.predict.assert_called_once_with(frame, conf=.45, imgsz=320, verbose=False)

    def test_desenha_duas_caixas_e_rotulos_no_lado_espelhado(self):
        preview = np.zeros((80, 100, 3), dtype=np.uint8)
        with patch("cv2.putText") as put_text:
            desenhar_deteccoes(preview, [ZUMBI, HOMEM])
        self.assertTupleEqual(tuple(preview[69, 70]), ROTULOS["zumbi"][1])
        self.assertTupleEqual(tuple(preview[69, 25]), ROTULOS["normal"][1])
        self.assertTupleEqual(tuple(preview[69, 10]), (0, 0, 0))
        self.assertEqual([chamada.args[1] for chamada in put_text.call_args_list], ["Zumbi 90%", "Homem 80%"])

    def test_preview_descarta_quadros_atrasados_e_limpa_caixas(self):
        cap = Mock()
        quadros = [np.full((80, 100, 3), n, dtype=np.uint8) for n in range(4)]
        cap.read.side_effect = [(True, frame) for frame in quadros]
        primeiro, segundo, terceiro = Future(), Future(), Future()
        executor = MagicMock()
        executor.__enter__.return_value.submit.side_effect = [primeiro, segundo, terceiro]
        exibidos = []

        def exibir(janela, preview):
            exibidos.append(preview)
            if len(exibidos) == 2:
                primeiro.set_result([ZUMBI, HOMEM])
            elif len(exibidos) == 3:
                segundo.set_result([])

        args = SimpleNamespace(modelo=Path("best.pt"), confianca=.35, imgsz=416, camera="0", porta=None)
        with (
            patch("projeto.camera", return_value=cap),
            patch("projeto.configurar_preview"),
            patch("detector_yolo.DetectorYOLO"),
            patch("concurrent.futures.ThreadPoolExecutor", return_value=executor),
            patch("cv2.imshow", side_effect=exibir),
            patch("cv2.waitKey", side_effect=[-1, -1, -1, 27]),
            patch("cv2.destroyAllWindows") as fechar_janelas,
        ):
            detectar(args)

        enviados = [chamada.args[1][0, 0, 0] for chamada in executor.__enter__.return_value.submit.call_args_list]
        self.assertEqual(enviados, [0, 2, 3])
        self.assertTrue(np.all(exibidos[1] == 1))
        self.assertTupleEqual(tuple(exibidos[2][69, 70]), ROTULOS["zumbi"][1])
        self.assertTupleEqual(tuple(exibidos[2][69, 25]), ROTULOS["normal"][1])
        self.assertTrue(np.all(exibidos[3] == 3))
        cap.release.assert_called_once()
        fechar_janelas.assert_called_once()

    def test_serial_responde_com_resultado_do_quadro_pedido(self):
        for mensagem, deteccoes, resposta in [
            (b"ANALISAR\n", [ZUMBI], b"Z\n"),
            (b"ANALISAR\n", [HOMEM], b"N\n"),
            (b"ANALISAR\n", [], b"N\n"),
            (b"ANALISAR\nLONGE\n", [ZUMBI], None),
        ]:
            with self.subTest(mensagem=mensagem, resposta=resposta):
                conexao = Mock(in_waiting=16)
                conexao.read.side_effect = [b"", mensagem, b""]
                cap = Mock()
                cap.read.return_value = (True, np.zeros((80, 100, 3), dtype=np.uint8))
                executor = MagicMock()
                submit = executor.__enter__.return_value.submit
                futuros = []
                for resultado in ([ZUMBI], deteccoes, []):
                    futuro = Future()
                    futuro.set_result(resultado)
                    futuros.append(futuro)
                submit.side_effect = futuros
                args = SimpleNamespace(modelo=Path("best.pt"), confianca=.35, imgsz=416,
                                       camera="0", porta="/dev/ttyUSB0")
                with (
                    patch("projeto.camera", return_value=cap),
                    patch("projeto.configurar_preview"),
                    patch("detector_yolo.DetectorYOLO"),
                    patch("concurrent.futures.ThreadPoolExecutor", return_value=executor),
                    patch("serial.Serial", return_value=conexao),
                    patch("cv2.imshow"),
                    patch("cv2.waitKey", side_effect=[-1, -1, 27]),
                    patch("cv2.destroyAllWindows"),
                ):
                    detectar(args)
                if resposta is None:
                    conexao.write.assert_not_called()
                else:
                    conexao.write.assert_called_once_with(resposta)
                conexao.close.assert_called_once()
