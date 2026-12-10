"""FlipBoxes runner가 사용하는 GUI hotkey helper.

로봇 action을 만들지 않고 O/R/M 같은 callback event만 전달한다. headless 실행에서는
구독을 만들지 않으므로 데이터 수집과 VLA deploy physics에 영향을 주지 않는다.
이 파일을 task 내부에 둬 다른 tutorial package 설치 여부에 의존하지 않게 한다.
"""

from __future__ import annotations

from collections.abc import Callable

import carb


class KeyboardHotkeys:
    """Omniverse keyboard event 구독의 생성과 해제를 관리한다."""

    def __init__(self, callbacks: dict[str, Callable[[], None]], enabled: bool = True):
        self._callbacks = {key.upper(): callback for key, callback in callbacks.items()}
        self._input = None
        self._keyboard = None
        self._keyboard_sub = None
        if enabled:
            self.enable()

    def enable(self) -> None:
        if self._keyboard_sub is not None:
            return
        try:
            import omni.appwindow

            self._input = carb.input.acquire_input_interface()
            self._keyboard = omni.appwindow.get_default_app_window().get_keyboard()
            self._keyboard_sub = self._input.subscribe_to_keyboard_events(
                self._keyboard, self._on_keyboard_event
            )
        except Exception as exc:
            print(f"[flip] keyboard hotkeys disabled: {exc}")

    def close(self) -> None:
        if self._keyboard_sub is not None:
            self._input.unsubscribe_to_keyboard_events(self._keyboard, self._keyboard_sub)
            self._keyboard_sub = None

    def _on_keyboard_event(self, event, *args, **kwargs) -> bool:
        if event.type != carb.input.KeyboardEventType.KEY_PRESS:
            return True
        key_input = event.input
        key_name = key_input.name if hasattr(key_input, "name") else str(key_input)
        callback = self._callbacks.get(key_name.upper())
        if callback is not None:
            callback()
        return True

