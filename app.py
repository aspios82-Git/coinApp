import time
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

from coin_app.coins import calculate_total
from coin_app.data import DifferenceBox, list_coin_examples, list_diff_pairs, load_diff_answers
from coin_app.differences import detect_differences
from coin_app.game import (
    GAME_TIME_LIMIT_SECONDS,
    judge_click,
    map_display_click,
    seconds_remaining,
)
from coin_app.vision import (
    SAMPLE_PIXELS_PER_MM,
    CoinCandidate,
    calibrate_pixels_per_mm,
    detect_coins,
)


REFERENCE_COIN_DIAMETERS_MM = {
    "현대 10원 (18.0 mm)": 18.0,
    "옛 10원 (22.86 mm)": 22.86,
    "50원 (21.6 mm)": 21.6,
    "100원 (24.0 mm)": 24.0,
    "500원 (26.5 mm)": 26.5,
}
DENOMINATIONS = (10, 50, 100, 500)


def _decode_image(image_bytes: bytes) -> np.ndarray:
    encoded = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("이미지를 읽을 수 없습니다. PNG 또는 JPEG 파일을 선택해 주세요.")
    return image


def _draw_candidates(
    image: np.ndarray,
    candidates: Tuple[CoinCandidate, ...],
) -> np.ndarray:
    annotated = image.copy()
    for index, candidate in enumerate(candidates, start=1):
        color = (40, 190, 40) if candidate.denomination is not None else (0, 165, 255)
        cv2.circle(
            annotated,
            (candidate.x, candidate.y),
            candidate.radius,
            color,
            3,
        )
        cv2.putText(
            annotated,
            str(index),
            (candidate.x - 12, candidate.y + 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 0, 0),
            2,
            cv2.LINE_AA,
        )
    return annotated


def _show_results(
    candidates: Tuple[CoinCandidate, ...],
    pixels_per_mm: Optional[float],
) -> None:
    counts: Dict[int, int] = {
        denomination: sum(
            candidate.denomination == denomination for candidate in candidates
        )
        for denomination in DENOMINATIONS
    }
    total = calculate_total(counts)
    unclassified = sum(candidate.denomination is None for candidate in candidates)

    st.subheader("인식 결과")
    metric_columns = st.columns(5)
    for column, denomination in zip(metric_columns, DENOMINATIONS):
        column.metric("{}원".format(denomination), counts[denomination])
    metric_columns[4].metric("합계", "{:,}원".format(total))

    st.table(
        [
            {"종류": "{}원".format(denomination), "개수": counts[denomination]}
            for denomination in DENOMINATIONS
        ]
    )
    st.caption("검출 후보 {}개".format(len(candidates)))
    if unclassified:
        st.warning(
            "{}개 후보는 종류를 확정하지 못해 합계에서 제외했습니다.".format(
                unclassified
            )
        )
    elif pixels_per_mm is None:
        st.info("기준 동전 보정 없이 색으로 구분 가능한 동전만 계산했습니다.")


def _coin_tab() -> None:
    st.title("한국 동전 합계 계산")
    st.caption("사진은 저장하지 않고 현재 실행 중에만 메모리에서 처리합니다.")
    input_mode = st.radio(
        "사진 입력 방법",
        ("예제 사진", "파일 업로드", "카메라 촬영"),
        horizontal=True,
    )

    image: Optional[np.ndarray] = None
    pixels_per_mm: Optional[float] = None
    is_example = input_mode == "예제 사진"

    if is_example:
        example_paths = {
            path.name: path for path in list_coin_examples()
        }
        selected_filename = st.selectbox(
            "예제 선택",
            tuple(example_paths),
        )
        selected_path = example_paths[selected_filename]
        image = cv2.imread(str(selected_path), cv2.IMREAD_COLOR)
        if image is None:
            st.error("예제 이미지를 읽지 못했습니다: {}".format(selected_path))
            return
        pixels_per_mm = SAMPLE_PIXELS_PER_MM
    elif input_mode == "파일 업로드":
        image_file = st.file_uploader(
            "동전 사진 선택",
            type=("png", "jpg", "jpeg"),
        )
        if image_file is None:
            st.info("처리할 사진을 선택해 주세요.")
            return
        try:
            image = _decode_image(image_file.getvalue())
        except ValueError as error:
            st.error(str(error))
            return
    else:
        image_file = st.camera_input("동전 사진 촬영")
        if image_file is None:
            st.info("카메라로 사진을 촬영해 주세요.")
            return
        try:
            image = _decode_image(image_file.getvalue())
        except ValueError as error:
            st.error(str(error))
            return

    if image is None:
        st.error("선택한 사진을 처리할 수 없습니다.")
        return

    initial_candidates = detect_coins(image, pixels_per_mm)
    if not is_example and initial_candidates:
        with st.expander("기준 동전으로 크기 보정 (선택)"):
            use_reference_coin = st.checkbox("기준 동전 보정 사용")
            if use_reference_coin:
                reference_label = st.selectbox(
                    "사진에서 알고 있는 동전 종류",
                    tuple(REFERENCE_COIN_DIAMETERS_MM),
                )
                reference_index = st.selectbox(
                    "사진 위 번호로 기준 동전 선택",
                    range(len(initial_candidates)),
                    format_func=lambda index: "후보 {} (반지름 {} px)".format(
                        index + 1, initial_candidates[index].radius
                    ),
                )
                pixels_per_mm = calibrate_pixels_per_mm(
                    initial_candidates[reference_index].radius,
                    REFERENCE_COIN_DIAMETERS_MM[reference_label],
                )
                st.caption("계산된 배율: {:.2f} px/mm".format(pixels_per_mm))

    candidates = detect_coins(image, pixels_per_mm)
    st.image(
        _draw_candidates(image, candidates),
        channels="BGR",
        caption="초록색: 분류됨 · 주황색: 미분류 · 숫자: 검출 후보",
        use_container_width=True,
    )
    if not candidates:
        st.warning("동전 후보를 찾지 못했습니다. 더 밝고 선명한 사진을 사용해 주세요.")
    _show_results(candidates, pixels_per_mm)
    if not is_example and pixels_per_mm is None:
        st.info("은색 후보를 분류하려면 사진 속 동전 1개를 기준 동전으로 지정하세요.")


@st.fragment(run_every=1)
def _render_active_game(
    image_a: np.ndarray,
    aligned_image_b: np.ndarray,
    boxes: Tuple[DifferenceBox, ...],
    round_id: int,
) -> None:
    active = st.session_state["diff_game_active"]
    started_at = st.session_state["diff_game_started_at"]
    if active and seconds_remaining(started_at) == 0:
        active = False
        st.session_state["diff_game_active"] = False
        st.session_state["diff_game_feedback"] = ("error", "시간이 끝났습니다.")

    image_height, image_width = image_a.shape[:2]
    image_a_rgb = cv2.cvtColor(image_a, cv2.COLOR_BGR2RGB)
    image_b_rgb = cv2.cvtColor(aligned_image_b, cv2.COLOR_BGR2RGB)
    left_column, right_column = st.columns(2)
    with left_column:
        st.markdown("**사진 A**")
        click_a = streamlit_image_coordinates(
            image_a_rgb,
            width="stretch",
            key="diff-image-a-{}".format(round_id),
            cursor="crosshair",
        )
    with right_column:
        st.markdown("**사진 B (정렬됨)**")
        click_b = streamlit_image_coordinates(
            image_b_rgb,
            width="stretch",
            key="diff-image-b-{}".format(round_id),
            cursor="crosshair",
        )

    click_events = []
    for side, click_value in (("a", click_a), ("b", click_b)):
        if not isinstance(click_value, dict):
            continue
        event_time = click_value.get("unix_time")
        state_key = "diff_game_last_click_{}".format(side)
        if event_time is None or event_time == st.session_state.get(state_key):
            continue
        st.session_state[state_key] = event_time
        click_events.append((event_time, click_value))

    for _, click_value in sorted(click_events, key=lambda event: event[0]):
        if not st.session_state["diff_game_active"]:
            break
        try:
            x, y = map_display_click(
                click_value["x"],
                click_value["y"],
                (click_value["width"], click_value["height"]),
                (image_width, image_height),
            )
        except (KeyError, TypeError, ValueError) as error:
            st.error("클릭 위치를 읽지 못했습니다: {}".format(error))
            continue

        status, _, found_indices = judge_click(
            boxes,
            frozenset(st.session_state["diff_game_found"]),
            x,
            y,
        )
        st.session_state["diff_game_found"] = set(found_indices)
        if status == "wrong":
            st.session_state["diff_game_feedback"] = ("error", "오답입니다. 다른 곳을 찾아보세요.")
        elif status == "duplicate":
            st.session_state["diff_game_feedback"] = ("warning", "이미 찾은 차이입니다.")
        elif status == "complete":
            st.session_state["diff_game_active"] = False
            st.session_state["diff_game_feedback"] = ("success", "모든 차이를 찾았습니다!")
        else:
            st.session_state["diff_game_feedback"] = ("success", "정답! 차이를 찾았습니다.")

    if st.session_state["diff_game_active"]:
        remaining = seconds_remaining(started_at)
        if remaining == 0:
            st.session_state["diff_game_active"] = False
            st.session_state["diff_game_feedback"] = ("error", "시간이 끝났습니다.")
    else:
        remaining = seconds_remaining(started_at)

    metric_columns = st.columns(2)
    metric_columns[0].metric(
        "남은 시간",
        "{}초".format(remaining),
    )
    metric_columns[1].metric(
        "찾은 차이",
        "{}/{}".format(len(st.session_state["diff_game_found"]), len(boxes)),
    )

    feedback_kind, feedback_text = st.session_state["diff_game_feedback"]
    if feedback_text:
        if feedback_kind == "success":
            st.success(feedback_text)
        elif feedback_kind == "warning":
            st.warning(feedback_text)
        else:
            st.error(feedback_text)

    if not st.session_state["diff_game_active"] and remaining == 0:
        st.info("제한 시간이 종료되었습니다. 다시 시작할 수 있습니다.")


def _game_tab() -> None:
    st.subheader("틀린 그림 찾기")
    st.caption("제한 시간 90초 안에 두 사진의 다른 위치를 클릭하세요.")
    pairs = list_diff_pairs()
    pair_names = tuple(pair.pair for pair in pairs)
    pair_by_name = {pair.pair: pair for pair in pairs}
    selected_pair = st.selectbox("예제 선택", pair_names, key="selected_diff_pair")

    if st.session_state.get("diff_game_pair") != selected_pair:
        st.session_state["diff_game_pair"] = selected_pair
        st.session_state["diff_game_active"] = False
        st.session_state["diff_game_found"] = set()
        st.session_state["diff_game_feedback"] = ("", "")
        st.session_state["diff_game_started_at"] = None

    st.session_state.setdefault("diff_game_active", False)
    st.session_state.setdefault("diff_game_found", set())
    st.session_state.setdefault("diff_game_feedback", ("", ""))
    st.session_state.setdefault("diff_game_started_at", None)
    st.session_state.setdefault("diff_game_round", 0)

    if st.button("게임 시작 / 다시 시작", key="start_diff_game"):
        st.session_state["diff_game_active"] = True
        st.session_state["diff_game_found"] = set()
        st.session_state["diff_game_feedback"] = ("", "")
        st.session_state["diff_game_started_at"] = time.monotonic()
        st.session_state["diff_game_round"] += 1
        st.session_state["diff_game_last_click_a"] = None
        st.session_state["diff_game_last_click_b"] = None

    if not st.session_state["diff_game_active"]:
        if st.session_state["diff_game_feedback"][1]:
            st.info(st.session_state["diff_game_feedback"][1])
        else:
            st.info("게임을 시작하면 사진 위를 클릭할 수 있습니다.")
        return

    selected_images = pair_by_name[selected_pair]
    image_a = cv2.imread(str(selected_images.image_a), cv2.IMREAD_COLOR)
    image_b = cv2.imread(str(selected_images.image_b), cv2.IMREAD_COLOR)
    if image_a is None or image_b is None:
        st.session_state["diff_game_active"] = False
        st.error("예제 이미지를 읽지 못했습니다: {}".format(selected_pair))
        return

    detection = detect_differences(image_a, image_b)
    if len(detection.candidates) != load_diff_answers()[selected_pair].n_diff:
        st.warning(
            "자동 검출 후보 수가 정답표와 다르지만, 게임 판정은 정답 박스를 기준으로 진행합니다."
        )
    _render_active_game(
        image_a,
        detection.aligned_image_b,
        load_diff_answers()[selected_pair].boxes,
        st.session_state["diff_game_round"],
    )


st.set_page_config(
    page_title="한국 동전 인식과 틀린 그림 찾기",
    page_icon="🪙",
    layout="wide",
)

coin_tab, game_tab = st.tabs(("동전 합계", "틀린 그림 찾기"))
with coin_tab:
    _coin_tab()
with game_tab:
    _game_tab()
