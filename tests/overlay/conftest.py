import os
from collections.abc import Callable

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication, QEvent, QPointF, QRectF, Qt  # noqa: E402
from PySide6.QtGui import QColor, QCursor, QFont, QLinearGradient, QPainter, QPen  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

from localdive.overlay import theme  # noqa: E402

BUTTON = (640, 60, 740, 100)
"""Global rectangle of the blue button painted by the backdrop."""

WIDE_FONT = os.environ.get("LOCALDIVE_TEST_WIDE_FONT") == "1"


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    yield app


@pytest.fixture(autouse=True)
def close_test_widgets(qapp: QApplication) -> None:
    existing = set(qapp.topLevelWidgets())
    yield
    for widget in qapp.topLevelWidgets():
        if widget not in existing:
            widget.close()
            widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    qapp.processEvents()


@pytest.fixture(autouse=True)
def wide_font(qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    """LOCALDIVE_TEST_WIDE_FONT=1 swaps in a wide font to reproduce wider system metrics."""
    if not WIDE_FONT:
        yield
        return

    def wider(px: int = theme.FONT_PX, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
        result = QFont()
        result.setFamilies(["DejaVu Serif", "Liberation Serif", "serif"])
        result.setPixelSize(int(px * 1.8))
        result.setWeight(weight)
        return result

    monkeypatch.setattr("localdive.overlay.pill.font", wider)
    monkeypatch.setattr("localdive.overlay.pointer.font", wider)
    yield


@pytest.fixture
def pump() -> Callable[[float], None]:
    """Process Qt events for a while, the way a running event loop would."""

    def run(seconds: float = 0.3) -> None:
        QTest.qWait(int(seconds * 1000))

    return run


class Backdrop(QWidget):
    """A stand-in for the desktop: gradient, a white window with text lines and a blue button."""

    def __init__(self, parent: QWidget | None = None, size: tuple[int, int] = (800, 240)) -> None:
        super().__init__(parent)
        self.setFixedSize(*size)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        gradient = QLinearGradient(0, 0, self.width(), self.height())
        gradient.setColorAt(0.0, QColor("#1F2A44"))
        gradient.setColorAt(1.0, QColor("#0F3D3E"))
        painter.fillRect(self.rect(), gradient)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(250, 250, 252))
        painter.drawRoundedRect(QRectF(40, 24, 720, 150), 10, 10)
        painter.setBrush(QColor(228, 231, 236))
        painter.drawRoundedRect(QRectF(60, 44, 320, 14), 4, 4)
        painter.drawRoundedRect(QRectF(60, 70, 240, 14), 4, 4)
        painter.drawRoundedRect(QRectF(60, 96, 280, 14), 4, 4)
        painter.setPen(QPen(QColor(200, 204, 210), 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(QRectF(440, 60, 180, 36), 6, 6)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(29, 78, 216))
        painter.drawRoundedRect(QRectF(*[float(value) for value in BUTTON]), 8, 8)
        painter.setBrush(QColor(255, 255, 255))
        painter.drawEllipse(QPointF(390, 140), 12, 12)
        painter.end()


class DesktopScene(QWidget):
    """A 1440 px sample desktop used by the committed overlay renders."""

    def __init__(self) -> None:
        super().__init__()
        self.setFixedSize(1440, 900)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#DCE4EF"))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#F8FAFC"))
        painter.drawRoundedRect(QRectF(120, 80, 1200, 700), 18, 18)
        painter.setBrush(QColor("#E8EDF4"))
        painter.drawRoundedRect(QRectF(120, 80, 1200, 56), 18, 18)
        painter.setBrush(QColor("#CBD5E1"))
        for x in (148, 172, 196):
            painter.drawEllipse(QPointF(x, 108), 6, 6)
        painter.setBrush(QColor("#DCE3EC"))
        painter.drawRoundedRect(QRectF(180, 190, 560, 24), 6, 6)
        painter.drawRoundedRect(QRectF(180, 238, 780, 18), 5, 5)
        painter.drawRoundedRect(QRectF(180, 274, 700, 18), 5, 5)
        painter.setBrush(QColor("#2563EB"))
        painter.drawRoundedRect(QRectF(1020, 286, 130, 52), 12, 12)
        painter.end()


@pytest.fixture
def backdrop(qapp: QApplication) -> Backdrop:
    QCursor.setPos(0, 239)
    widget = Backdrop()
    widget.show()
    return widget


@pytest.fixture
def desktop_scene(qapp: QApplication) -> DesktopScene:
    widget = DesktopScene()
    widget.show()
    return widget
