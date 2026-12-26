import base64
import binascii
import copy
import os
import threading
import time
from functools import partial
from pathlib import Path

import torch
from PySide6 import QtCore, QtGui, QtWidgets
from shiboken6 import delete as shiboken_delete
from shiboken6 import isValid

import app.ui.widgets.actions.common_actions as common_widget_actions
from app.helpers import face_sets
from app.helpers.app_metadata import get_app_display_metadata
from app.helpers.miscellaneous import DFMModelManager, ParametersDict, ThumbnailManager
from app.helpers.typing_helper import (
    ControlTypes,
    FacesParametersTypes,
    MarkerTypes,
    ParametersTypes,
)
from app.processors.models_data import (
    models_dir as global_models_dir,
)  # For UNet model discovery
from app.processors.models_data import trt_rtx_models
from app.processors.utils import trt_rtx
from app.processors.models_processor import ModelsProcessor
from app.processors.restorer_updater import (
    cancel_restorer_update,
    close_restorer_updater,
)
from app.processors.utils import platform_support
from app.processors.video_processor import VideoProcessor
from app.processors.workers.function_worker import FunctionWorker
from app.ui.core.main_window import Ui_MainWindow
from app.ui.widgets import sortable_widgets, ui_workers, widget_components
from app.ui.widgets.actions import (
    card_actions,
    control_actions,
    face_set_actions,
    filter_actions,
    graphics_view_actions,
    input_faces_list_actions,
    job_manager_actions,
    layout_actions,
    list_view_actions,
    preset_actions,
    save_load_actions,
    target_videos_list_actions,
    video_control_actions,
)
from app.ui.widgets.actions.video_seek_actions import CompositeTimelineWidget
from app.ui.widgets.advanced_embedding_editor import EmbeddingGUI
from app.ui.widgets.card_manager import CardLayoutMode, CardManager
from app.ui.widgets.common_layout_data import COMMON_LAYOUT_DATA
from app.ui.widgets.denoiser_layout_data import DENOISER_LAYOUT_DATA
from app.ui.widgets.event_filters import (
    DockDropEventFilter,
    GraphicsViewEventFilter,
    ListWidgetEventFilter,
    VideoSeekSliderEventFilter,
    videoSeekSliderLineEditEventFilter,
)
from app.ui.widgets.face_editor_layout_data import FACE_EDITOR_LAYOUT_DATA
from app.ui.widgets.loading_indicator import LoadingIndicator
from app.ui.widgets.settings_layout_data import SETTINGS_LAYOUT_DATA
from app.ui.widgets.swapper_layout_data import (
    MASK_SHOW_DEFAULT,
    MASK_SHOW_OPTIONS,
    SWAPPER_LAYOUT_DATA,
)

# --- Constants ---
DENOISER_MODE_SINGLE_STEP = "Single Step (Fast)"
DENOISER_MODE_FULL_RESTORE = "Full Restore (DDIM)"
DENOISER_MODE_FULL_RESTORE_DPM2M = "Full Restore (DPM++ 2M)"
DENOISER_FULL_RESTORE_MODES = (
    DENOISER_MODE_FULL_RESTORE,
    DENOISER_MODE_FULL_RESTORE_DPM2M,
)

ParametersWidgetTypes = dict[
    str,
    widget_components.ToggleButton
    | widget_components.SelectionBox
    | widget_components.ParameterDecimalSlider
    | widget_components.ParameterSlider
    | widget_components.ParameterLineEdit,
]

_FACE_STRIP_MAX_HEIGHT = 120
_FACE_STRIP_LIST_HEIGHT = 80
_FACE_STRIP_BUTTONS_HEIGHT = 32
_FACES_PANEL_ROW_HEIGHT = 147
# Bottom (faces / embeddings) area. Only the detected-faces list is capped;
# the embeddings list takes whatever width is left, so it follows the window.
_FACES_LIST_MIN_WIDTH = 150
_EMBEDDINGS_LIST_MIN_WIDTH = 200
_EMBEDDINGS_SEARCH_MAX_WIDTH = 320


class _IrisSourcePreviewWidget(QtWidgets.QFrame):
    """Compact Layout Tab preview showing the analyzed input face/embedding iris and color swatch."""

    profile_ready = QtCore.Signal(int, object, bool)

    def __init__(self, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self.setFrameShape(QtWidgets.QFrame.Shape.StyledPanel)
        self.setStyleSheet(
            "_IrisSourcePreviewWidget {"
            " background-color: rgba(255, 255, 255, 0.03);"
            " border: 1px solid #3c3f41;"
            " border-radius: 5px;"
            "}"
        )
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )

        outer = QtWidgets.QHBoxLayout(self)
        outer.setContentsMargins(20, 4, 6, 4)
        outer.setSpacing(8)

        self.thumb_label = QtWidgets.QLabel("No Iris", self)
        self.thumb_label.setFixedSize(64, 44)
        self.thumb_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.thumb_label.setStyleSheet(
            "QLabel { border: 1px solid #4a4d50; border-radius: 3px;"
            " background-color: #181818; color: #7a7d80; font-size: 9px; }"
        )
        outer.addWidget(self.thumb_label)

        self.swatch_label = QtWidgets.QLabel(self)
        self.swatch_label.setFixedSize(22, 44)
        self.swatch_label.setStyleSheet(
            "QLabel { border: 1px solid #4a4d50; border-radius: 3px; background-color: #262626; }"
        )
        outer.addWidget(self.swatch_label)

        info_col = QtWidgets.QVBoxLayout()
        info_col.setContentsMargins(0, 0, 0, 0)
        info_col.setSpacing(2)

        self.color_label = QtWidgets.QLabel("Input Iris: Not sampled", self)
        self.color_label.setStyleSheet(
            "font-weight: bold; font-size: 10px; color: #e2e4e6;"
        )
        info_col.addWidget(self.color_label)

        self.source_label = QtWidgets.QLabel("Assign an input face or embedding", self)
        self.source_label.setStyleSheet("font-size: 9px; color: #9aa0a6;")
        info_col.addWidget(self.source_label)
        info_col.addStretch(1)

        outer.addLayout(info_col, 1)

        self.resample_button = QtWidgets.QPushButton("↻", self)
        self.resample_button.setFixedSize(26, 26)
        self.resample_button.setToolTip(
            "Re-analyze assigned input faces / embeddings for iris color and thumbnail."
        )
        outer.addWidget(self.resample_button)

        self._last_profile: dict | None = None

    def set_loading(self, message: str = "Analyzing input eyes...") -> None:
        self.source_label.setText(message)

    def set_profile(
        self,
        profile: dict | None,
        placeholder_hint: str = "Assign an input face or embedding",
    ) -> None:
        self._last_profile = profile
        if not isinstance(profile, dict) or "rgb" not in profile:
            self.thumb_label.setPixmap(QtGui.QPixmap())
            self.thumb_label.setText("No Iris")
            self.swatch_label.setPixmap(QtGui.QPixmap())
            self.color_label.setText("Input Iris: Not sampled")
            self.source_label.setText(placeholder_hint)
            self.setToolTip(placeholder_hint)
            return

        rgb = profile["rgb"]
        r, g, b = (round(max(0.0, min(255.0, float(v)))) for v in rgb)
        hex_code = f"#{r:02X}{g:02X}{b:02X}"
        self.color_label.setText(f"Input Iris: {hex_code}")

        src = str(profile.get("source_label") or "input face")
        wb_tag = " (sclera WB)" if profile.get("sclera_wb_applied") else ""
        self.source_label.setText(f"from {src}")
        self.setToolTip(f"Sampled input iris {hex_code} from {src}{wb_tag}")

        # Draw solid or 2-zone (outer stroma + inner collarette) color swatch.
        swatch = QtGui.QPixmap(22, 44)
        swatch.fill(QtGui.QColor(r, g, b))
        inner_rgb = profile.get("inner_rgb")
        outer_rgb = profile.get("outer_rgb")
        if (
            isinstance(inner_rgb, (list, tuple))
            and isinstance(outer_rgb, (list, tuple))
            and len(inner_rgb) == 3
            and len(outer_rgb) == 3
        ):
            diff = sum(abs(float(a) - float(bv)) for a, bv in zip(inner_rgb, outer_rgb))
            if diff > 16.0:
                ir, ig, ib = (round(max(0.0, min(255.0, float(v)))) for v in inner_rgb)
                orr, og, ob = (round(max(0.0, min(255.0, float(v)))) for v in outer_rgb)
                painter = QtGui.QPainter(swatch)
                painter.fillRect(0, 0, 22, 22, QtGui.QColor(orr, og, ob))
                painter.fillRect(0, 22, 22, 22, QtGui.QColor(ir, ig, ib))
                painter.end()
        self.swatch_label.setPixmap(swatch)

        # Decode optional base64 PNG eye close-up thumbnail.
        thumb_b64 = profile.get("thumbnail_png_b64") or ""
        pix = QtGui.QPixmap()
        if isinstance(thumb_b64, str) and thumb_b64:
            try:
                raw = base64.b64decode(thumb_b64, validate=True)
                pix.loadFromData(raw, "PNG")
            except (ValueError, binascii.Error):
                pix = QtGui.QPixmap()
        if not pix.isNull():
            scaled = pix.scaled(
                self.thumb_label.size(),
                QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                QtCore.Qt.TransformationMode.SmoothTransformation,
            )
            self.thumb_label.setText("")
            self.thumb_label.setPixmap(scaled)
        else:
            self.thumb_label.setPixmap(QtGui.QPixmap())
            self.thumb_label.setText("No Img")


class MainWindow(QtWidgets.QMainWindow, Ui_MainWindow):
    placeholder_update_signal = QtCore.Signal(QtWidgets.QListWidget, bool)
    gpu_memory_update_signal = QtCore.Signal(int, int)
    model_loading_signal = QtCore.Signal()
    model_loaded_signal = QtCore.Signal()
    display_messagebox_signal = QtCore.Signal(str, str, QtWidgets.QWidget)
    theme_changed = QtCore.Signal(str)

    def initialize_variables(self):
        self.video_loader_worker: ui_workers.TargetMediaLoaderWorker | None = None
        self.input_faces_loader_worker: ui_workers.InputFacesLoaderWorker | None = None
        self.target_videos_filter_worker = ui_workers.FilterWorker(
            main_window=self, search_text="", filter_list="target_videos"
        )
        self.input_faces_filter_worker = ui_workers.FilterWorker(
            main_window=self, search_text="", filter_list="input_faces"
        )
        self.merged_embeddings_filter_worker = ui_workers.FilterWorker(
            main_window=self, search_text="", filter_list="merged_embeddings"
        )
        # 1. Initialize Resource Manager
        self.models_processor = ModelsProcessor(self)

        # 2. Initialize Function Dispatcher (Facade) passing the Resource Manager
        self.function_worker = FunctionWorker(self.models_processor)

        # 3. Initialize Video Pipeline
        self.video_processor = VideoProcessor(self)

        # Connect the signals from the worker thread to our new slots
        self.models_processor.show_build_dialog.connect(self.show_build_dialog)
        self.models_processor.hide_build_dialog.connect(self.hide_build_dialog)
        self.video_processor.face_likeness_updated_signal.connect(
            self._on_face_likeness_updated
        )
        self.video_processor.processing_stopped_signal.connect(
            self._on_face_likeness_processing_stopped
        )

        self.target_videos: dict[
            str, widget_components.TargetMediaCardButton
        ] = {}  # Contains button objects of target videos (Set as list instead of single video to support batch processing in future)
        self.target_faces: dict[
            str, widget_components.TargetFaceCardButton
        ] = {}  # Contains button objects of target faces
        self.input_faces: dict[
            str, widget_components.InputFaceCardButton
        ] = {}  # Contains button objects of source faces (images)
        self.merged_embeddings: dict[str, widget_components.EmbeddingCardButton] = {}
        self.cur_selected_target_face_button: (
            widget_components.TargetFaceCardButton | None
        ) = None
        self.selected_video_button: widget_components.TargetMediaCardButton | None = (
            None
        )
        self.selected_target_face_id = None
        self._rightFacesStrip = None  # Container-Widget
        self._rightFacesButtonsRow = None  # HLayout für Buttons
        self._faceButtonsOriginalTexts = {}  # zum Wiederherstellen
        self._rightFacesStripVisible = False
        self._theatre_normal_panel_states: dict[str, bool] | None = None
        self._theatre_mode_panel_states: dict[str, bool] | None = None
        self._fullscreen_restore_was_maximized = False
        self._fullscreen_restore_geometry = None
        self._theatre_forced_fullscreen = False
        self.panel_visibility_state: dict[str, bool] = {
            "target_media": True,
            "input_faces": True,
            "jobs": True,
            "faces": True,
            "parameters": True,
        }
        self.swap_faces_enabled = False
        self.edit_faces_enabled = False
        self.view_face_compare_enabled = False
        self.view_face_mask_enabled = False
        self.view_face_likeness_enabled = False
        self._last_face_likeness_result = None
        self._face_likeness_playback_paused = False
        self.viewer_mode_actions_enabled = True

        # --- Initialize Managers ---
        self.thumbnail_manager = ThumbnailManager()
        self.dfm_model_manager = DFMModelManager()

        self.parameters: FacesParametersTypes = {}
        self.default_parameters: ParametersTypes = ParametersDict({}, {})
        self.copied_parameters: ParametersTypes = {}
        self.current_widget_parameters: ParametersTypes = {}

        self.markers: MarkerTypes = {}  # Video Markers (Contains parameters for each face)
        self.issue_frames_by_face: dict[str, set[int]] = {}
        self.issue_frames: set[int] = set()
        self.dropped_frames: set[int] = set()
        self.scan_tools_expanded = False
        self.scan_issue_worker = None
        self.parameters_list = {}
        self.control: ControlTypes = {
            "TargetMediaFolderRecursiveToggle": False,
            "InputFacesFolderRecursiveToggle": False,
        }
        self.parameter_widgets: ParametersWidgetTypes = {}
        # First-run defaults only: a saved workspace's own section states
        # (loaded later) always take priority over these. Keeps the two
        # sections people touch every session open, collapses the rest so
        # the Face Swap tab isn't a wall of expanded accordions on launch.
        self.parameter_section_states: dict[str, bool] = {
            "swapper:swapper": True,
            "swapper:masks": True,
            "swapper:swap_strength_and_likeness": False,
            "swapper:original_face_parsers": False,
            "swapper:textures_and_colors": False,
            "swapper:face_landmarks_correction": False,
            "swapper:blend_adjustments": False,
            "swapper:face_re_aging": False,
        }
        self.parameter_sections: dict[str, widget_components.CollapsibleSection] = {}

        # UNet related
        self.previous_kv_file_selection = ""
        self.current_kv_tensors_map: dict[str, torch.Tensor] | None = None
        self.fixed_unet_model_name = "RefLDM_UNET_EXTERNAL_KV"

        self.loaded_embedding_filename: str = ""

        # List of (start_frame, end_frame) tuples for job segments
        # end_frame can be None if a start marker is set but the end is not yet set.
        self.job_marker_pairs: list[tuple[int, int | None]] = []

        self.last_target_media_folder_path = ""
        self.last_input_media_folder_path = ""
        self._loaded_target_folder_paths: list[str] = []
        self._dropped_target_file_paths: list[str] = []
        self._loaded_input_face_folder_paths: list[str] = []
        self._dropped_input_face_paths: list[str] = []

        self.is_full_screen = False
        self.is_batch_processing = False

        # This flag is used to make sure new loaded media is properly fit into the graphics frame on the first load
        self.project_root_path = Path(__file__).resolve().parent.parent.parent
        self.last_workspace_path = self.project_root_path / "last_workspace.json"
        # Face Sets: store folder ("" = default) and sets whose photos are loaded
        self.face_sets_folder: str = ""
        self.loaded_face_sets: dict[str, face_sets.FaceSet] = {}
        self.actual_models_dir_path = self.project_root_path / global_models_dir
        self.loading_new_media = False

        self.gpu_memory_update_signal.connect(
            partial(common_widget_actions.set_gpu_memory_progressbar_value, self)
        )
        self.placeholder_update_signal.connect(
            partial(common_widget_actions.update_placeholder_visibility, self)
        )
        self.model_loading_signal.connect(
            partial(common_widget_actions.show_model_loading_dialog, self)
        )
        self.model_loaded_signal.connect(
            partial(common_widget_actions.hide_model_loading_dialog, self)
        )
        self.display_messagebox_signal.connect(
            partial(common_widget_actions.create_and_show_messagebox, self)
        )
        self.last_seek_read_failed = False
        self.embedding_editor_window = None

        # Set by the "Quit without Saving" action so closeEvent skips the autosave.
        self.quit_without_saving = False

        # Deferred dock state restore state (re-applies saved QDockWidget
        # widths once the window reaches its target size after show/maximize).
        self._pending_dock_state: QtCore.QByteArray | None = None
        self._pending_dock_state_generation: int = 0
        self._pending_dock_state_expect_maximized: bool = False
        self._pending_dock_state_expect_fullscreen: bool = False
        self._pending_dock_state_expected_width: int | None = None
        self._pending_dock_state_deadline: float = 0.0
        self._pending_dock_state_reapply_queued: bool = False
        self._applying_dock_state: bool = False

        self._initialize_target_videos_dimension_ranges()

    def _initialize_target_videos_dimension_ranges(self):
        """Range the minimum width/height filters from 0 up to 8K UHD (7680x4320)."""
        max_width, max_height = 7680, 4320

        self.targetVideosWidthSlider.setRange(0, max_width)
        self.targetVideosWidthSlider.setSingleStep(max_width // 100)
        self.targetVideosWidthSpinBox.setRange(0, max_width)

        self.targetVideosHeightSlider.setRange(0, max_height)
        self.targetVideosHeightSlider.setSingleStep(max_height // 100)
        self.targetVideosHeightSpinBox.setRange(0, max_height)

    def initialize_widgets(self):
        # Rebuild Target Media and Input Faces docks with compact toolbars,
        # folder grouping, virtualized CardManager rendering, and drag-and-drop.
        self._rebuild_target_media_panel()
        self._rebuild_input_faces_panel()

        # Initialize list widgets with consistent sizing and layout configuration
        list_view_actions.initialize_media_list_widgets(self)
        list_view_actions.initialize_embeddings_list_widget(self)
        list_view_actions.setup_embedding_tabs(self)
        face_set_actions.setup_face_set_tab(self)
        self._configure_output_folder_controls()
        self._configure_file_menu_actions()

        # Set up Menu Actions
        layout_actions.set_up_menu_actions(self)

        # Set up placeholder texts in ListWidgets (Target Videos and Input Faces)
        list_view_actions.set_up_list_widget_placeholder(self, self.targetVideosList)
        list_view_actions.set_up_list_widget_placeholder(self, self.inputFacesList)

        # Empty-list click-to-browse fallback filter (drops handled by SortableListWidget & DockDropEventFilter)
        self._list_widget_event_filter = ListWidgetEventFilter(self, self)
        self.targetVideosList.installEventFilter(self._list_widget_event_filter)
        self.targetVideosList.viewport().installEventFilter(
            self._list_widget_event_filter
        )
        self.inputFacesList.installEventFilter(self._list_widget_event_filter)
        self.inputFacesList.viewport().installEventFilter(
            self._list_widget_event_filter
        )
        target_videos_list_actions.install_target_thumbnail_zoom(self)

        # Set up folder open buttons for Target and Input
        self.buttonTargetVideosPath.clicked.connect(
            partial(list_view_actions.select_target_medias, self, "folder")
        )
        self._initialize_target_videos_list_widgets()  # search, sorting, filters
        self.buttonInputFacesPath.clicked.connect(
            partial(list_view_actions.select_input_face_images, self, "folder")
        )
        self._initialize_input_faces_list_widgets()  # search, sorting, filters

        # Initialize graphics frame to view frames
        self.scene = QtWidgets.QGraphicsScene()
        self.graphicsViewFrame.setScene(self.scene)
        # Event filter to start playing when clicking on frame
        self._graphics_event_filter = GraphicsViewEventFilter(
            self,
            self.graphicsViewFrame,
        )
        self.graphicsViewFrame.installEventFilter(self._graphics_event_filter)

        video_control_actions.enable_zoom_and_pan(self, self.graphicsViewFrame)

        # --- SWAP NATIVE SLIDER WITH COMPOSITE TIMELINE ---
        timeline_layout = self.verticalLayout_timeline

        index = timeline_layout.indexOf(self.videoSeekSlider)
        timeline_layout.removeWidget(self.videoSeekSlider)
        self.videoSeekSlider.deleteLater()

        # 1. Instantiate the composite container
        self.timelineContainer = CompositeTimelineWidget(self.scrollAreaWidgetContents)

        # 2. Re-assign the global references so the rest of the app doesn't break
        self.videoSeekSlider = self.timelineContainer.slider
        self.thumbnailTrack = self.timelineContainer.thumbnail_track

        self.videoSeekSlider.setObjectName("videoSeekSlider")
        self.videoSeekSlider.setOrientation(QtCore.Qt.Orientation.Horizontal)

        # 3. Expand the scroll area to fit both the slider and the 40px thumbnails
        self.timelineScrollArea.setMinimumHeight(85)
        self.timelineScrollArea.setMaximumHeight(85)

        # 4. Insert the CONTAINER into the UI
        timeline_layout.insertWidget(index, self.timelineContainer)

        self.timelineContainer.setup(self)

        self._video_slider_event_filter = VideoSeekSliderEventFilter(
            self, self.videoSeekSlider
        )
        self.videoSeekSlider.installEventFilter(self._video_slider_event_filter)

        self.videoSeekSlider.valueChanged.connect(
            partial(video_control_actions.on_change_video_seek_slider, self)
        )
        self.videoSeekSlider.sliderPressed.connect(
            partial(video_control_actions.on_slider_pressed, self)
        )
        self.videoSeekSlider.sliderReleased.connect(
            partial(video_control_actions.on_slider_released, self)
        )

        video_control_actions.set_up_timeline_zoom(self)

        self.frameAdvanceButton.clicked.connect(
            partial(video_control_actions.advance_video_slider_by_n_frames, self)
        )
        self.frameRewindButton.clicked.connect(
            partial(video_control_actions.rewind_video_slider_by_n_frames, self)
        )

        # JOB MANAGER changes addMarkerButton connection
        self.addMarkerButton.clicked.connect(
            partial(video_control_actions.show_add_marker_menu, self)
        )
        self.removeMarkerButton.clicked.connect(
            partial(video_control_actions.remove_video_slider_marker, self)
        )
        self.nextMarkerButton.clicked.connect(
            partial(video_control_actions.move_slider_to_next_nearest_marker, self)
        )
        self.previousMarkerButton.clicked.connect(
            partial(video_control_actions.move_slider_to_previous_nearest_marker, self)
        )
        video_control_actions.add_scan_review_controls(self)
        video_control_actions.initialize_media_button_icons(self)

        self.viewFullScreenButton.clicked.connect(
            partial(video_control_actions.view_fullscreen, self)
        )
        # Set up videoSeekLineEdit and add the event filter to handle changes
        video_control_actions.set_up_video_seek_line_edit(self)

        # 1. Create a strict container widget to prevent layout explosion
        self.rightSideMediaWidget = QtWidgets.QWidget(self.mediaLayout)
        self.rightSideMediaWidget.setMaximumHeight(85)

        self.rightSideMediaLayout = QtWidgets.QVBoxLayout(self.rightSideMediaWidget)
        self.rightSideMediaLayout.setContentsMargins(0, 0, 0, 0)
        self.rightSideMediaLayout.setSpacing(2)
        self.rightSideMediaLayout.setAlignment(QtCore.Qt.AlignmentFlag.AlignVCenter)

        # Add descriptive label above the boxes
        self.boxesLabel = QtWidgets.QLabel(
            "Frame | Time | FPS", self.rightSideMediaWidget
        )
        self.boxesLabel.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        font = self.boxesLabel.font()
        font.setPointSize(8)
        self.boxesLabel.setFont(font)

        self.boxesLayout = QtWidgets.QHBoxLayout()
        self.boxesLayout.setContentsMargins(0, 0, 0, 0)
        self.boxesLayout.setSpacing(4)

        self.zoomLayout = QtWidgets.QHBoxLayout()
        self.zoomLayout.setContentsMargins(0, 0, 0, 0)
        self.zoomLayout.setSpacing(4)

        # 2. Extract existing widgets from the native horizontal layout
        self.horizontalLayoutMediaSlider.removeWidget(self.videoSeekLineEdit)
        self.horizontalLayoutMediaSlider.removeWidget(self.zoomLabel)
        self.horizontalLayoutMediaSlider.removeWidget(self.timelineZoomSlider)

        # Reparent existing widgets so Qt doesn't complain about layout parenting
        self.videoSeekLineEdit.setParent(self.rightSideMediaWidget)
        self.zoomLabel.setParent(self.rightSideMediaWidget)
        self.timelineZoomSlider.setParent(self.rightSideMediaWidget)

        # 3. Instantiate the new LineEdits
        self.videoTimeLineEdit = QtWidgets.QLineEdit(self.rightSideMediaWidget)
        self.videoTimeLineEdit.setObjectName("videoTimeLineEdit")
        self.videoTimeLineEdit.setReadOnly(True)
        self.videoTimeLineEdit.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.videoTimeLineEdit.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.videoTimeLineEdit.setMaximumSize(QtCore.QSize(55, 16777215))
        self.videoTimeLineEdit.setToolTip("Current Time (mm:ss)")

        self.videoFpsLineEdit = QtWidgets.QLineEdit(self.rightSideMediaWidget)
        self.videoFpsLineEdit.setObjectName("videoFpsLineEdit")
        self.videoFpsLineEdit.setReadOnly(True)
        self.videoFpsLineEdit.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.videoFpsLineEdit.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.videoFpsLineEdit.setFixedWidth(56)
        self.videoFpsLineEdit.setText("0/0")
        self.videoFpsLineEdit.setToolTip("Source video FPS / measured playback FPS")

        # 4. Populate the sub-layouts
        self.boxesLayout.addWidget(self.videoSeekLineEdit)
        self.boxesLayout.addWidget(self.videoTimeLineEdit)
        self.boxesLayout.addWidget(self.videoFpsLineEdit)

        self.zoomLayout.addWidget(self.zoomLabel)
        self.zoomLayout.addWidget(self.timelineZoomSlider)

        # 5. Assemble the right side container
        self.rightSideMediaLayout.addWidget(self.boxesLabel)
        self.rightSideMediaLayout.addLayout(self.boxesLayout)
        self.rightSideMediaLayout.addLayout(self.zoomLayout)

        # 6. Insert the safe container back into the UI next to the timeline
        self.horizontalLayoutMediaSlider.addWidget(self.rightSideMediaWidget)

        video_control_actions.update_video_time_line_edit(self, 0)

        # Restore the zoom slider to standard width since it now has its own row
        self.timelineZoomSlider.setFixedWidth(100)

        self._video_seek_line_edit_event_filter = videoSeekSliderLineEditEventFilter(
            self, self.videoSeekLineEdit
        )
        self.videoSeekLineEdit.installEventFilter(
            self._video_seek_line_edit_event_filter
        )

        # Audio toggle
        self.liveSoundButton.toggled.connect(
            partial(video_control_actions.toggle_live_sound, self)
        )

        # Connect the Play/Stop button to the play_video method
        self.buttonMediaPlay.toggled.connect(
            partial(video_control_actions.play_video, self)
        )
        self.buttonMediaRecord.toggled.connect(
            partial(video_control_actions.record_video, self)
        )
        # self.buttonMediaStop.clicked.connect(partial(self.video_processor.stop_processing))
        self.findTargetFacesButton.clicked.connect(
            partial(card_actions.find_target_faces, self, clear_removed_faces=True)
        )
        self.clearTargetFacesButton.clicked.connect(
            partial(card_actions.clear_target_faces, self)
        )
        self.inputFacesSearchBox.textChanged.connect(
            partial(filter_actions.filter_input_faces, self)
        )
        self.inputEmbeddingsSearchBox.textChanged.connect(
            partial(filter_actions.filter_merged_embeddings, self)
        )
        self.openEditorButton.clicked.connect(self.open_embedding_editor)
        self.openEmbeddingButton.clicked.connect(
            partial(save_load_actions.open_embeddings_from_file, self)
        )
        self.saveEmbeddingButton.clicked.connect(
            partial(save_load_actions.save_embeddings_to_file, self)
        )
        self.saveEmbeddingAsButton.clicked.connect(
            partial(save_load_actions.save_embeddings_to_file, self, True)
        )

        self.swap_faces_enabled = bool(self.swapfacesButton.isChecked())
        self.edit_faces_enabled = bool(self.editFacesButton.isChecked())
        self.swapfacesButton.toggled.connect(self._on_swap_faces_toggled)
        self.editFacesButton.toggled.connect(self._on_edit_faces_toggled)
        if getattr(self, "faceCompareCheckBox", None) is not None:
            self.view_face_compare_enabled = bool(self.faceCompareCheckBox.isChecked())
            self.faceCompareCheckBox.toggled.connect(self._on_compare_checkbox_toggled)
        if getattr(self, "faceMaskCheckBox", None) is not None:
            self.view_face_mask_enabled = bool(self.faceMaskCheckBox.isChecked())
            self.faceMaskCheckBox.toggled.connect(self._on_mask_checkbox_toggled)

        self.swapfacesButton.clicked.connect(
            partial(video_control_actions.process_swap_faces, self)
        )
        self.editFacesButton.clicked.connect(
            partial(video_control_actions.process_edit_faces, self)
        )
        # Connect the button click to our new model management function
        self.editFacesButton.clicked.connect(
            partial(control_actions.handle_face_editor_button_click, self)
        )
        self.saveImageButton.clicked.connect(
            partial(video_control_actions.save_current_frame_to_file, self)
        )
        self.batchImageButton.clicked.connect(
            partial(video_control_actions.process_batch_images, self, False)
        )
        self.batchallImageButton.clicked.connect(
            partial(video_control_actions.process_batch_images, self, True)
        )
        self.clearMemoryButton.clicked.connect(
            partial(control_actions.clear_gpu_memory, self)
        )

        QtCore.QTimer.singleShot(0, self._configure_faces_panel_button_column)
        self.theatreModeButton.clicked.connect(
            partial(video_control_actions.toggle_theatre_mode, self)
        )

        self._install_view_panel_toggle_actions()
        self._install_view_navigation_actions()
        self._install_media_controls_layout()
        self._install_compare_mask_toggle_buttons()
        self._install_media_controls_separator()
        self._apply_custom_bottom_layout()
        QtCore.QTimer.singleShot(0, self._install_dynamic_sizing)
        self.verticalSpacer.changeSize(
            20,
            0,
            QtWidgets.QSizePolicy.Policy.Minimum,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )
        self.verticalLayout.setSpacing(3)
        self.gridLayout_2.setContentsMargins(9, 2, 9, 9)
        self.verticalLayout.invalidate()
        QtCore.QTimer.singleShot(0, self._normalize_media_control_button_sizes)

        layout_actions.add_widgets_to_tab_layout(
            self,
            LAYOUT_DATA=COMMON_LAYOUT_DATA,
            layoutWidget=self.commonWidgetsLayout,
            data_type="parameter",
            section_namespace="common",
        )
        layout_actions.add_widgets_to_tab_layout(
            self,
            LAYOUT_DATA=DENOISER_LAYOUT_DATA,
            layoutWidget=self.denoiserWidgetsLayout,
            data_type="control",
            section_namespace="denoiser",
        )

        # --- INJECT PURGE KV MAP STORAGE BUTTON ---
        self.purgeKVMapsButton = QtWidgets.QPushButton("Purge Unused K/V Maps", self)
        self.purgeKVMapsButton.setToolTip(
            "Scans the registry and safely deletes orphaned K/V map tensors to free up disk space."
        )
        self.purgeKVMapsButton.setIcon(
            self.style().standardIcon(QtWidgets.QStyle.StandardPixmap.SP_TrashIcon)
        )
        self.denoiserWidgetsLayout.addWidget(self.purgeKVMapsButton)
        self.purgeKVMapsButton.clicked.connect(
            partial(save_load_actions.purge_unused_kv_maps, self)
        )

        layout_actions.add_widgets_to_tab_layout(
            self,
            LAYOUT_DATA=SWAPPER_LAYOUT_DATA,
            layoutWidget=self.swapWidgetsLayout,
            data_type="parameter",
            section_namespace="swapper",
        )
        common_widget_actions.create_default_parameter(
            self, "MaskShowSelection", MASK_SHOW_DEFAULT
        )
        self._connect_mask_show_selection_sync()
        self._setup_iris_color_widget_decorations()
        # The layout was made before --gpu-id was known.
        SETTINGS_LAYOUT_DATA["General"]["ProvidersPrioritySelection"]["options"] = (
            platform_support.available_execution_providers(self.gpu_id)
        )
        layout_actions.add_widgets_to_tab_layout(
            self,
            LAYOUT_DATA=SETTINGS_LAYOUT_DATA,
            layoutWidget=self.settingsWidgetsLayout,
            data_type="control",
            section_namespace="settings",
        )
        layout_actions.add_widgets_to_tab_layout(
            self,
            LAYOUT_DATA=FACE_EDITOR_LAYOUT_DATA,
            layoutWidget=self.faceEditorWidgetsLayout,
            data_type="parameter",
            section_namespace="face_editor",
        )

        # Set up output folder select button (It is inside the settings tab Widget)
        self.outputFolderButton.clicked.connect(
            partial(list_view_actions.select_output_media_folder, self)
        )
        common_widget_actions.create_control(self, "OutputMediaFolder", "")
        self.outputOpenButton.clicked.connect(
            partial(list_view_actions.open_output_media_folder, self)
        )

        # Initialize presets list and buttons
        preset_actions.refresh_presets_list(self)
        preset_actions.setup_preset_list_context_menu(self)
        self.applyPresetButton.clicked.connect(
            partial(preset_actions.apply_selected_preset, self)
        )
        self.savePresetButton.clicked.connect(
            partial(preset_actions.save_current_as_preset, self)
        )
        self.controlPresetButton.clicked.connect(
            partial(preset_actions.control_preset_toggle, self)
        )
        self.presetsList.itemDoubleClicked.connect(
            partial(preset_actions.handle_preset_double_click, self)
        )
        self.presetsList.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)

        # Initialize current_widget_parameters with default values
        self.current_widget_parameters = ParametersDict(
            copy.deepcopy(self.default_parameters), self.default_parameters
        )
        self._populate_denoiser_unet_models()
        self._populate_reference_kv_tensors()

        # Initialize the button states
        video_control_actions.reset_media_buttons(self)

        # Set GPU Memory Progressbar
        font = self.vramProgressBar.font()
        font.setBold(True)
        self.vramProgressBar.setFont(font)
        common_widget_actions.update_gpu_memory_progressbar(self)
        self.loading_indicator = LoadingIndicator(self, self.graphicsViewFrame)
        # Set face_swap_tab as the default focused tab
        self.tabWidget.setCurrentIndex(0)
        # widget_actions.add_groupbox_and_widgets_from_layout_map(self)

        job_manager_actions.setup_job_manager_ui(self)
        self._constrain_job_manager_min_width()

        # Connect Denoiser Mode SelectionBox signals to update visibility
        denoiser_mode_before_combo = self.parameter_widgets.get(
            "DenoiserModeSelectionBefore"
        )
        if denoiser_mode_before_combo:
            denoiser_mode_before_combo.currentTextChanged.connect(
                partial(self.update_denoiser_controls_visibility_for_pass, "Before")
            )
            initial_mode_before = self.control.get(
                "DenoiserModeSelectionBefore", DENOISER_MODE_SINGLE_STEP
            )
            self.update_denoiser_controls_visibility_for_pass(
                "Before", initial_mode_before
            )

        denoiser_mode_after_first_combo = self.parameter_widgets.get(
            "DenoiserModeSelectionAfterFirst"
        )
        if denoiser_mode_after_first_combo:
            denoiser_mode_after_first_combo.currentTextChanged.connect(
                partial(self.update_denoiser_controls_visibility_for_pass, "AfterFirst")
            )
            initial_mode_after_first = self.control.get(
                "DenoiserModeSelectionAfterFirst", DENOISER_MODE_SINGLE_STEP
            )
            self.update_denoiser_controls_visibility_for_pass(
                "AfterFirst", initial_mode_after_first
            )

        denoiser_mode_after_combo = self.parameter_widgets.get(
            "DenoiserModeSelectionAfter"
        )
        if denoiser_mode_after_combo:
            denoiser_mode_after_combo.currentTextChanged.connect(
                partial(self.update_denoiser_controls_visibility_for_pass, "After")
            )
            initial_mode_after = self.control.get(
                "DenoiserModeSelectionAfter", DENOISER_MODE_SINGLE_STEP
            )
            self.update_denoiser_controls_visibility_for_pass(
                "After", initial_mode_after
            )

        # Initialize the dedicated progress dialog for TensorRT builds.
        # This object is created here, in the main GUI thread.
        self.build_progress_dialog = QtWidgets.QProgressDialog(self)
        flags = self.build_progress_dialog.windowFlags()
        flags &= ~QtCore.Qt.WindowCloseButtonHint
        self.build_progress_dialog.setWindowFlags(flags)
        self.build_progress_dialog.setCancelButton(None)
        self.build_progress_dialog.setWindowModality(
            QtCore.Qt.WindowModality.WindowModal
        )
        self.build_progress_dialog.setRange(0, 0)  # Indeterminate (busy) mode
        self.build_progress_dialog.close()  # Ensure it's hidden on startup

        self.scan_progress_dialog = QtWidgets.QProgressDialog(self)
        scan_flags = self.scan_progress_dialog.windowFlags()
        scan_flags &= ~QtCore.Qt.WindowCloseButtonHint
        self.scan_progress_dialog.setWindowFlags(scan_flags)
        self.scan_progress_dialog.setWindowModality(
            QtCore.Qt.WindowModality.WindowModal
        )
        self.scan_progress_dialog.setCancelButtonText("Abort")
        self.scan_progress_dialog.setAutoClose(False)
        self.scan_progress_dialog.setAutoReset(False)
        self.scan_progress_dialog.close()

        from app.ui.widgets.actions import frame_step_actions, screenshot_actions

        frame_step_actions.add_frame_step_controls(self)
        screenshot_actions.add_screenshot_controls(self)
        self._install_face_likeness_controls()

    def _configure_output_folder_controls(self):
        style = self.style()
        closed_folder_icon = style.standardIcon(
            QtWidgets.QStyle.StandardPixmap.SP_DirIcon
        )
        if self.buttonTargetVideosPath.icon().isNull():
            self.buttonTargetVideosPath.setIcon(closed_folder_icon)
        if self.buttonInputFacesPath.icon().isNull():
            self.buttonInputFacesPath.setIcon(closed_folder_icon)
        self.outputFolderButton.setText("")
        self.outputFolderButton.setIcon(closed_folder_icon)
        self.outputFolderButton.setToolTip("Select Output Directory")
        self.outputOpenButton.setText("")
        self.outputOpenButton.setIcon(
            style.standardIcon(QtWidgets.QStyle.StandardPixmap.SP_DialogOpenButton)
        )
        self.outputOpenButton.setToolTip("Open Output Directory")

    def _configure_file_menu_actions(self):
        self.actionOpen_Videos_Folder.setText("Load Target Media Folder")
        self.actionOpen_Video_Files.setText("Load Target Media Files")
        self.actionLoad_Source_Images_Folder.setText("Load Input Faces Folder")
        self.actionLoad_Source_Image_Files.setText("Load Input Face Files")

        self.actionOpen_Target_Media_Folder = QtGui.QAction(
            "Open Target Media Folder", self.menuFile
        )
        self.actionOpen_Input_Faces_Folder = QtGui.QAction(
            "Open Input Faces Folder", self.menuFile
        )
        self.actionOpen_Output_Folder = QtGui.QAction(
            "Open Output Folder", self.menuFile
        )

        self.menuFile.clear()
        self.menuFile.addAction(self.actionLoad_SavedWorkspace)
        self.menuFile.addAction(self.actionReset_to_LastWorkspace)
        self.menuFile.addAction(self.actionSave_LastWorkspace)
        self.menuFile.addAction(self.actionSave_CurrentWorkspace)
        self.menuFile.addSeparator()
        self.menuFile.addAction(self.actionOpen_Videos_Folder)
        self.menuFile.addAction(self.actionOpen_Video_Files)
        self.menuFile.addAction(self.actionLoad_Source_Images_Folder)
        self.menuFile.addAction(self.actionLoad_Source_Image_Files)
        self.menuFile.addSeparator()
        self.menuFile.addAction(self.actionOpen_Target_Media_Folder)
        self.menuFile.addAction(self.actionOpen_Input_Faces_Folder)
        self.menuFile.addAction(self.actionOpen_Output_Folder)
        self.menuFile.addSeparator()
        self.menuFile.addAction(self.actionLoad_Embeddings)
        self.menuFile.addAction(self.actionSave_Embeddings)
        self.menuFile.addAction(self.actionSave_Embeddings_As)
        self.menuFile.addSeparator()
        self.menuFile.addAction(self.actionQuit_WithoutSaving)
        self.menuFile.addAction(self.actionQuit)

    def _make_toggle_icon(self, off_path: str, on_path: str) -> QtGui.QIcon:
        icon = QtGui.QIcon()
        icon.addFile(
            off_path, QtCore.QSize(), QtGui.QIcon.Mode.Normal, QtGui.QIcon.State.Off
        )
        icon.addFile(
            on_path, QtCore.QSize(), QtGui.QIcon.Mode.Normal, QtGui.QIcon.State.On
        )
        return icon

    def _rebuild_target_media_panel(self) -> None:
        """Rebuild Target Media dock with compact toolbar, folder groups, and CardManager."""
        old_contents = self.dockWidgetContents
        container = QtWidgets.QWidget(self.input_Target_DockWidget)
        container.setObjectName("targetMediaPanelContainer")
        container.setMinimumWidth(0)

        root_layout = QtWidgets.QVBoxLayout(container)
        root_layout.setContentsMargins(4, 4, 4, 4)
        root_layout.setSpacing(4)

        # Keep legacy widgets hidden for API/test/workspace compatibility, and
        # reparent every preserved widget out of old_contents BEFORE deleting
        # old_contents synchronously so stale C++ QWidgetItem entries are
        # purged from Shiboken's BindingManager prior to FlowLayout creation.
        for preserved_widget in (
            self.targetVideosPathLineEdit,
            self.targetVideosListProgressBar,
            self.buttonTargetVideosPath,
            self.targetVideosSearchBox,
            self.targetVideosSearchResetButton,
            self.targetVideosFilterMenuButton,
            self.targetVideosSortComboBox,
            self.sortTargetVideosDirectionButton,
            self.targetVideosFilterImagesCheckBox,
            self.targetVideosFilterVideosCheckBox,
            self.targetVideosFilterWebcamsCheckBox,
            self.targetVideosWidthSlider,
            self.targetVideosWidthSpinBox,
            self.targetVideosHeightSlider,
            self.targetVideosHeightSpinBox,
            self.targetVideosList,
        ):
            preserved_widget.setParent(container)
        self.targetVideosPathLineEdit.setVisible(False)
        self.targetVideosListProgressBar.setVisible(False)
        for legacy_label_name in ("label_4", "label_2", "label_3"):
            legacy_lbl = getattr(self, legacy_label_name, None)
            if legacy_lbl is not None:
                legacy_lbl.setParent(container)
                legacy_lbl.setVisible(False)

        self.input_Target_DockWidget.setWidget(container)
        self.input_Target_DockWidget.setAcceptDrops(True)
        self.input_Target_DockWidget.setMinimumWidth(0)
        self.dockWidgetContents = container
        if old_contents is not None and old_contents is not container:
            for stale_layout_attr in (
                "gridLayout_4",
                "vboxLayout",
                "horizontalLayout_7",
                "horizontalLayout_7b",
                "horizontalLayout_9",
                "horizontalLayout_9a",
                "horizontalLayout_9b_gridLayout_3",
            ):
                if hasattr(self, stale_layout_attr):
                    setattr(self, stale_layout_attr, None)
            if isValid(old_contents):
                old_contents.setParent(None)
                shiboken_delete(old_contents)

        # Row 1: Select Folder + Subfolders + Keep Folders + Size Preset ComboBox (wrapping FlowLayout)
        row1_widget = QtWidgets.QWidget(container)
        row1_widget.setObjectName("targetVideosToolbarRow")
        row1_widget.setMinimumWidth(0)
        row1_widget.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Preferred,
            QtWidgets.QSizePolicy.Policy.Preferred,
        )
        row1 = widget_components.FlowLayout(
            row1_widget, margin=0, h_spacing=6, v_spacing=4
        )
        self._target_media_toolbar_widget = row1_widget
        self._target_media_toolbar_layout = row1

        self.buttonTargetVideosPath.setParent(row1_widget)
        self.buttonTargetVideosPath.setText("Select Folder")
        self.buttonTargetVideosPath.setFlat(False)
        self.buttonTargetVideosPath.setIcon(
            QtGui.QIcon(":/glyphs/media/glyphs/folder_on.svg")
        )
        self.buttonTargetVideosPath.setIconSize(QtCore.QSize(16, 16))
        self.buttonTargetVideosPath.setFixedHeight(26)
        self.buttonTargetVideosPath.setToolTip("Choose Target Media Folder")
        self._set_compact_control_font(self.buttonTargetVideosPath)
        row1.addWidget(self.buttonTargetVideosPath)

        self.targetVideosSubfoldersCheckBox = QtWidgets.QCheckBox(
            "Subfolders", row1_widget
        )
        self.targetVideosSubfoldersCheckBox.setObjectName(
            "targetVideosSubfoldersCheckBox"
        )
        self.targetVideosSubfoldersCheckBox.setToolTip(
            "Include media files from subfolders"
        )
        self._set_compact_control_font(self.targetVideosSubfoldersCheckBox)
        row1.addWidget(self.targetVideosSubfoldersCheckBox)

        self.targetVideosKeepFoldersCheckBox = QtWidgets.QCheckBox(
            "Keep Folders", row1_widget
        )
        self.targetVideosKeepFoldersCheckBox.setObjectName(
            "targetVideosKeepFoldersCheckBox"
        )
        self.targetVideosKeepFoldersCheckBox.setToolTip(
            "Keep already loaded folders when selecting a new folder"
        )
        self._set_compact_control_font(self.targetVideosKeepFoldersCheckBox)
        row1.addWidget(self.targetVideosKeepFoldersCheckBox)

        self.targetVideosSizeComboBox = QtWidgets.QComboBox(row1_widget)
        self.targetVideosSizeComboBox.setObjectName("targetVideosSizeComboBox")
        self.targetVideosSizeComboBox.setFixedHeight(24)
        self.targetVideosSizeComboBox.setFixedWidth(76)
        self.targetVideosSizeComboBox.setToolTip(
            "Thumbnail card size preset (or Ctrl+Wheel to zoom smoothly)"
        )
        row1.addWidget(self.targetVideosSizeComboBox)
        root_layout.addWidget(row1_widget)

        # Row 2: Search + Clear + Filter/Sort Toggle
        row2 = QtWidgets.QHBoxLayout()
        row2.setContentsMargins(0, 0, 0, 0)
        row2.setSpacing(4)

        self.targetVideosSearchBox.setParent(container)
        self.targetVideosSearchBox.setPlaceholderText("Search Videos/Images...")
        self.targetVideosSearchBox.setFixedHeight(26)
        self.targetVideosSearchBox.setMinimumWidth(0)
        row2.addWidget(self.targetVideosSearchBox, 1)

        self.targetVideosSearchResetButton.setParent(container)
        self.targetVideosSearchResetButton.setText("")
        self.targetVideosSearchResetButton.setIcon(
            QtGui.QIcon(":/glyphs/media/glyphs/times_on.svg")
        )
        self.targetVideosSearchResetButton.setIconSize(QtCore.QSize(14, 14))
        self.targetVideosSearchResetButton.setFixedSize(28, 26)
        self.targetVideosSearchResetButton.setToolTip("Clear search")
        row2.addWidget(self.targetVideosSearchResetButton)

        self.targetVideosFilterMenuButton.setParent(container)
        self.targetVideosFilterMenuButton.setText("")
        self.targetVideosFilterMenuButton.setCheckable(True)
        self.targetVideosFilterMenuButton.setIcon(
            self._make_toggle_icon(
                ":/glyphs/media/glyphs/filter_bold.svg",
                ":/glyphs/media/glyphs/filter_on.svg",
            )
        )
        self.targetVideosFilterMenuButton.setIconSize(QtCore.QSize(16, 16))
        self.targetVideosFilterMenuButton.setFixedSize(30, 26)
        self.targetVideosFilterMenuButton.setToolTip("Show/hide sorting and filters")
        row2.addWidget(self.targetVideosFilterMenuButton)
        root_layout.addLayout(row2)

        # Row 3: Collapsible Sort & Filter Drawer
        self.targetVideosFilterContainer = QtWidgets.QWidget(container)
        self.targetVideosFilterContainer.setObjectName("targetVideosFilterContainer")
        self.targetVideosFilterContainer.setMinimumWidth(0)
        filter_layout = QtWidgets.QVBoxLayout(self.targetVideosFilterContainer)
        filter_layout.setContentsMargins(0, 2, 0, 2)
        filter_layout.setSpacing(4)

        sort_row = QtWidgets.QHBoxLayout()
        sort_row.setContentsMargins(0, 0, 0, 0)
        sort_row.setSpacing(4)

        self.targetVideosSortComboBox.setParent(self.targetVideosFilterContainer)
        self.targetVideosSortComboBox.setFixedHeight(24)
        self.targetVideosSortComboBox.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.targetVideosSortComboBox.setMinimumContentsLength(6)
        self.targetVideosSortComboBox.setMinimumWidth(0)
        sort_row.addWidget(self.targetVideosSortComboBox, 1)

        self.sortTargetVideosDirectionButton.setParent(self.targetVideosFilterContainer)
        self.sortTargetVideosDirectionButton.setText("")
        self.sortTargetVideosDirectionButton.setCheckable(True)
        self.sortTargetVideosDirectionButton.setIcon(
            self._make_toggle_icon(
                ":/glyphs/media/glyphs/sort-amount-up_bold.svg",
                ":/glyphs/media/glyphs/sort-amount-down_bold.svg",
            )
        )
        self.sortTargetVideosDirectionButton.setIconSize(QtCore.QSize(16, 16))
        self.sortTargetVideosDirectionButton.setFixedSize(30, 24)
        self.sortTargetVideosDirectionButton.setToolTip(
            "Toggle ascending / descending sort order"
        )
        sort_row.addWidget(self.sortTargetVideosDirectionButton)
        filter_layout.addLayout(sort_row)

        type_filter_widget = QtWidgets.QWidget(self.targetVideosFilterContainer)
        type_filter_widget.setObjectName("targetVideosTypeFilterRow")
        type_filter_widget.setMinimumWidth(0)
        type_filter_widget.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Preferred,
            QtWidgets.QSizePolicy.Policy.Preferred,
        )
        type_filter_layout = widget_components.FlowLayout(
            type_filter_widget, margin=0, h_spacing=6, v_spacing=2
        )
        self._target_media_type_filter_widget = type_filter_widget
        self._target_media_type_filter_layout = type_filter_layout
        for cb in (
            self.targetVideosFilterImagesCheckBox,
            self.targetVideosFilterVideosCheckBox,
            self.targetVideosFilterWebcamsCheckBox,
        ):
            cb.setParent(type_filter_widget)
            type_filter_layout.addWidget(cb)
        filter_layout.addWidget(type_filter_widget)

        dims_grid = QtWidgets.QGridLayout()
        dims_grid.setContentsMargins(0, 0, 0, 0)
        dims_grid.setHorizontalSpacing(6)
        dims_grid.setVerticalSpacing(2)

        min_w_lbl = QtWidgets.QLabel("Min W", self.targetVideosFilterContainer)
        min_h_lbl = QtWidgets.QLabel("Min H", self.targetVideosFilterContainer)
        self.targetVideosWidthSlider.setParent(self.targetVideosFilterContainer)
        self.targetVideosWidthSlider.setMinimumWidth(20)
        self.targetVideosWidthSpinBox.setParent(self.targetVideosFilterContainer)
        self.targetVideosWidthSpinBox.setFixedWidth(74)
        self.targetVideosHeightSlider.setParent(self.targetVideosFilterContainer)
        self.targetVideosHeightSlider.setMinimumWidth(20)
        self.targetVideosHeightSpinBox.setParent(self.targetVideosFilterContainer)
        self.targetVideosHeightSpinBox.setFixedWidth(74)

        dims_grid.addWidget(min_w_lbl, 0, 0)
        dims_grid.addWidget(self.targetVideosWidthSlider, 0, 1)
        dims_grid.addWidget(self.targetVideosWidthSpinBox, 0, 2)
        dims_grid.addWidget(min_h_lbl, 1, 0)
        dims_grid.addWidget(self.targetVideosHeightSlider, 1, 1)
        dims_grid.addWidget(self.targetVideosHeightSpinBox, 1, 2)
        dims_grid.setColumnStretch(1, 1)
        filter_layout.addLayout(dims_grid)

        self.targetVideosFilterContainer.setVisible(False)
        root_layout.addWidget(self.targetVideosFilterContainer)

        # Row 4: Target Media List
        self.targetVideosList.setParent(container)
        self.targetVideosList.setMinimumWidth(0)
        self.targetVideosList.setSortingEnabled(False)
        self.targetVideosList.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection
        )
        self.targetVideosList.setAcceptDrops(True)
        root_layout.addWidget(self.targetVideosList, 1)

        # CardManager owns delegate painting, 16:9 sizing, preset dropdown, and Ctrl+Wheel zoom
        self.target_media_card_manager = CardManager(
            self.targetVideosList,
            layout_mode=CardLayoutMode.WIDESCREEN_16_9,
            show_text=True,
            size_combo=self.targetVideosSizeComboBox,
            parent=self,
        )
        self.theme_changed.connect(self.target_media_card_manager.refresh_theme)

        # Dock-level drag-and-drop
        container.setAcceptDrops(True)
        self._target_dock_drop_filter = DockDropEventFilter(
            partial(target_videos_list_actions.handle_dropped_target_paths, self),
            parent=self.input_Target_DockWidget,
        )
        self.input_Target_DockWidget.installEventFilter(self._target_dock_drop_filter)
        container.installEventFilter(self._target_dock_drop_filter)

        # List signals
        self.targetVideosList.pathsDropped.connect(
            partial(target_videos_list_actions.handle_dropped_target_paths, self)
        )
        self.targetVideosList.itemClicked.connect(
            partial(target_videos_list_actions.on_target_item_clicked, self)
        )
        self.targetVideosList.setContextMenuPolicy(
            QtCore.Qt.ContextMenuPolicy.CustomContextMenu
        )
        self.targetVideosList.customContextMenuRequested.connect(
            partial(target_videos_list_actions.show_target_context_menu, self)
        )
        self.targetVideosSubfoldersCheckBox.toggled.connect(
            partial(target_videos_list_actions.on_target_subfolders_toggled, self)
        )

    def _rebuild_input_faces_panel(self) -> None:
        """Rebuild Input Faces dock with compact toolbar, folder groups, and CardManager (no 2-line labels)."""
        old_contents = getattr(self, "dockWidgetContents_Faces", None)
        old_list = self.inputFacesList

        container = QtWidgets.QWidget(self.input_Faces_DockWidget)
        container.setObjectName("inputFacesPanelContainer")
        container.setMinimumWidth(0)

        root_layout = QtWidgets.QVBoxLayout(container)
        root_layout.setContentsMargins(4, 4, 4, 4)
        root_layout.setSpacing(4)

        # Reparent preserved widgets out of old_contents and synchronously delete
        # old_contents BEFORE instantiating FlowLayout so stale C++ QWidgetItem
        # entries are removed from Shiboken's BindingManager first.
        for preserved_widget in (
            self.inputFacesPathLineEdit,
            self.buttonInputFacesPath,
            self.inputFacesSearchBox,
        ):
            preserved_widget.setParent(container)
        self.inputFacesPathLineEdit.setVisible(False)

        self.input_Faces_DockWidget.setWidget(container)
        self.input_Faces_DockWidget.setAcceptDrops(True)
        self.input_Faces_DockWidget.setMinimumWidth(0)
        self.dockWidgetContents_Faces = container
        if old_contents is not None and old_contents is not container:
            for stale_layout_attr in (
                "gridLayout_Faces",
                "vboxLayout_Faces",
                "horizontalLayout_Faces",
            ):
                if hasattr(self, stale_layout_attr):
                    setattr(self, stale_layout_attr, None)
            if isValid(old_contents):
                old_contents.setParent(None)
                shiboken_delete(old_contents)

        # Row 1: Select Folder + Subfolders + Keep Folders + Size Preset ComboBox (wrapping FlowLayout)
        row1_widget = QtWidgets.QWidget(container)
        row1_widget.setObjectName("inputFacesToolbarRow")
        row1_widget.setMinimumWidth(0)
        row1_widget.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Preferred,
            QtWidgets.QSizePolicy.Policy.Preferred,
        )
        row1 = widget_components.FlowLayout(
            row1_widget, margin=0, h_spacing=6, v_spacing=4
        )
        self._input_faces_toolbar_widget = row1_widget
        self._input_faces_toolbar_layout = row1

        self.buttonInputFacesPath.setParent(row1_widget)
        self.buttonInputFacesPath.setText("Select Folder")
        self.buttonInputFacesPath.setFlat(False)
        self.buttonInputFacesPath.setIcon(
            QtGui.QIcon(":/glyphs/media/glyphs/folder_on.svg")
        )
        self.buttonInputFacesPath.setIconSize(QtCore.QSize(16, 16))
        self.buttonInputFacesPath.setFixedHeight(26)
        self.buttonInputFacesPath.setToolTip("Choose Input Faces Folder")
        self._set_compact_control_font(self.buttonInputFacesPath)
        row1.addWidget(self.buttonInputFacesPath)

        self.inputFacesSubfoldersCheckBox = QtWidgets.QCheckBox(
            "Subfolders", row1_widget
        )
        self.inputFacesSubfoldersCheckBox.setObjectName("inputFacesSubfoldersCheckBox")
        self.inputFacesSubfoldersCheckBox.setToolTip(
            "Include face images from subfolders"
        )
        self._set_compact_control_font(self.inputFacesSubfoldersCheckBox)
        row1.addWidget(self.inputFacesSubfoldersCheckBox)

        self.inputFacesKeepFoldersCheckBox = QtWidgets.QCheckBox(
            "Keep Folders", row1_widget
        )
        self.inputFacesKeepFoldersCheckBox.setObjectName(
            "inputFacesKeepFoldersCheckBox"
        )
        self.inputFacesKeepFoldersCheckBox.setToolTip(
            "Keep already loaded folders when selecting a new folder"
        )
        self._set_compact_control_font(self.inputFacesKeepFoldersCheckBox)
        row1.addWidget(self.inputFacesKeepFoldersCheckBox)

        self.inputFacesSizeComboBox = QtWidgets.QComboBox(row1_widget)
        self.inputFacesSizeComboBox.setObjectName("inputFacesSizeComboBox")
        self.inputFacesSizeComboBox.setFixedHeight(24)
        self.inputFacesSizeComboBox.setFixedWidth(76)
        self.inputFacesSizeComboBox.setToolTip(
            "Thumbnail card size preset (or Ctrl+Wheel to zoom smoothly)"
        )
        row1.addWidget(self.inputFacesSizeComboBox)
        root_layout.addWidget(row1_widget)

        # Row 2: Search + Clear + Filter/Sort Toggle
        row2 = QtWidgets.QHBoxLayout()
        row2.setContentsMargins(0, 0, 0, 0)
        row2.setSpacing(4)

        self.inputFacesSearchBox.setParent(container)
        self.inputFacesSearchBox.setPlaceholderText("Search Faces...")
        self.inputFacesSearchBox.setFixedHeight(26)
        self.inputFacesSearchBox.setMinimumWidth(0)
        row2.addWidget(self.inputFacesSearchBox, 1)

        self.inputFacesSearchResetButton = QtWidgets.QPushButton(container)
        self.inputFacesSearchResetButton.setObjectName("inputFacesSearchResetButton")
        self.inputFacesSearchResetButton.setText("")
        self.inputFacesSearchResetButton.setIcon(
            QtGui.QIcon(":/glyphs/media/glyphs/times_on.svg")
        )
        self.inputFacesSearchResetButton.setIconSize(QtCore.QSize(14, 14))
        self.inputFacesSearchResetButton.setFixedSize(28, 26)
        self.inputFacesSearchResetButton.setEnabled(False)
        self.inputFacesSearchResetButton.setToolTip("Clear search")
        row2.addWidget(self.inputFacesSearchResetButton)

        self.inputFacesFilterMenuButton = QtWidgets.QPushButton(container)
        self.inputFacesFilterMenuButton.setObjectName("inputFacesFilterMenuButton")
        self.inputFacesFilterMenuButton.setText("")
        self.inputFacesFilterMenuButton.setCheckable(True)
        self.inputFacesFilterMenuButton.setIcon(
            self._make_toggle_icon(
                ":/glyphs/media/glyphs/filter_bold.svg",
                ":/glyphs/media/glyphs/filter_on.svg",
            )
        )
        self.inputFacesFilterMenuButton.setIconSize(QtCore.QSize(16, 16))
        self.inputFacesFilterMenuButton.setFixedSize(30, 26)
        self.inputFacesFilterMenuButton.setToolTip("Show/hide sorting and filters")
        row2.addWidget(self.inputFacesFilterMenuButton)
        root_layout.addLayout(row2)

        # Row 3: Collapsible Sort & Filter Drawer (no video/webcam toggles for Input Faces)
        self.inputFacesFilterContainer = QtWidgets.QWidget(container)
        self.inputFacesFilterContainer.setObjectName("inputFacesFilterContainer")
        self.inputFacesFilterContainer.setMinimumWidth(0)
        filter_layout = QtWidgets.QVBoxLayout(self.inputFacesFilterContainer)
        filter_layout.setContentsMargins(0, 2, 0, 2)
        filter_layout.setSpacing(4)

        sort_row = QtWidgets.QHBoxLayout()
        sort_row.setContentsMargins(0, 0, 0, 0)
        sort_row.setSpacing(4)

        self.inputFacesSortComboBox = QtWidgets.QComboBox(
            self.inputFacesFilterContainer
        )
        self.inputFacesSortComboBox.setObjectName("inputFacesSortComboBox")
        self.inputFacesSortComboBox.setFixedHeight(24)
        self.inputFacesSortComboBox.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.inputFacesSortComboBox.setMinimumContentsLength(6)
        self.inputFacesSortComboBox.setMinimumWidth(0)
        sort_row.addWidget(self.inputFacesSortComboBox, 1)

        self.sortInputFacesDirectionButton = QtWidgets.QPushButton(
            self.inputFacesFilterContainer
        )
        self.sortInputFacesDirectionButton.setObjectName(
            "sortInputFacesDirectionButton"
        )
        self.sortInputFacesDirectionButton.setText("")
        self.sortInputFacesDirectionButton.setCheckable(True)
        self.sortInputFacesDirectionButton.setIcon(
            self._make_toggle_icon(
                ":/glyphs/media/glyphs/sort-amount-up_bold.svg",
                ":/glyphs/media/glyphs/sort-amount-down_bold.svg",
            )
        )
        self.sortInputFacesDirectionButton.setIconSize(QtCore.QSize(16, 16))
        self.sortInputFacesDirectionButton.setFixedSize(30, 24)
        self.sortInputFacesDirectionButton.setToolTip(
            "Toggle ascending / descending sort order"
        )
        sort_row.addWidget(self.sortInputFacesDirectionButton)
        filter_layout.addLayout(sort_row)

        dims_grid = QtWidgets.QGridLayout()
        dims_grid.setContentsMargins(0, 0, 0, 0)
        dims_grid.setHorizontalSpacing(6)
        dims_grid.setVerticalSpacing(2)

        min_w_lbl = QtWidgets.QLabel("Min W", self.inputFacesFilterContainer)
        min_h_lbl = QtWidgets.QLabel("Min H", self.inputFacesFilterContainer)

        self.inputFacesWidthSlider = QtWidgets.QSlider(
            QtCore.Qt.Orientation.Horizontal, self.inputFacesFilterContainer
        )
        self.inputFacesWidthSlider.setObjectName("inputFacesWidthSlider")
        self.inputFacesWidthSlider.setRange(0, 7680)
        self.inputFacesWidthSlider.setSingleStep(76)
        self.inputFacesWidthSlider.setMinimumWidth(20)

        self.inputFacesWidthSpinBox = QtWidgets.QSpinBox(self.inputFacesFilterContainer)
        self.inputFacesWidthSpinBox.setObjectName("inputFacesWidthSpinBox")
        self.inputFacesWidthSpinBox.setRange(0, 7680)
        self.inputFacesWidthSpinBox.setSuffix("px")
        self.inputFacesWidthSpinBox.setFixedWidth(74)

        self.inputFacesHeightSlider = QtWidgets.QSlider(
            QtCore.Qt.Orientation.Horizontal, self.inputFacesFilterContainer
        )
        self.inputFacesHeightSlider.setObjectName("inputFacesHeightSlider")
        self.inputFacesHeightSlider.setRange(0, 4320)
        self.inputFacesHeightSlider.setSingleStep(43)
        self.inputFacesHeightSlider.setMinimumWidth(20)

        self.inputFacesHeightSpinBox = QtWidgets.QSpinBox(
            self.inputFacesFilterContainer
        )
        self.inputFacesHeightSpinBox.setObjectName("inputFacesHeightSpinBox")
        self.inputFacesHeightSpinBox.setRange(0, 4320)
        self.inputFacesHeightSpinBox.setSuffix("px")
        self.inputFacesHeightSpinBox.setFixedWidth(74)

        dims_grid.addWidget(min_w_lbl, 0, 0)
        dims_grid.addWidget(self.inputFacesWidthSlider, 0, 1)
        dims_grid.addWidget(self.inputFacesWidthSpinBox, 0, 2)
        dims_grid.addWidget(min_h_lbl, 1, 0)
        dims_grid.addWidget(self.inputFacesHeightSlider, 1, 1)
        dims_grid.addWidget(self.inputFacesHeightSpinBox, 1, 2)
        dims_grid.setColumnStretch(1, 1)
        filter_layout.addLayout(dims_grid)

        self.inputFacesFilterContainer.setVisible(False)
        root_layout.addWidget(self.inputFacesFilterContainer)

        # Row 4: Replace plain QListWidget with InputFacesListWidget (SortableListWidget)
        self.inputFacesList = sortable_widgets.InputFacesListWidget(container)
        self.inputFacesList.setObjectName("inputFacesList")
        self.inputFacesList.setMinimumWidth(0)
        self.inputFacesList.setSortingEnabled(False)
        self.inputFacesList.setAutoScroll(False)
        self.inputFacesList.setAcceptDrops(True)
        # NoSelection keeps multi-check via CheckedRole visually unambiguous
        self.inputFacesList.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.NoSelection
        )
        root_layout.addWidget(self.inputFacesList, 1)

        if (
            old_list is not None
            and old_list is not self.inputFacesList
            and isValid(old_list)
        ):
            old_list.deleteLater()

        # Re-bind legacy FilterWorker reference to the new InputFacesListWidget
        if getattr(self, "input_faces_filter_worker", None) is not None:
            self.input_faces_filter_worker.filter_list_widget = self.inputFacesList

        # CardManager: 1:1 square cards WITHOUT 2-line filenames underneath (tooltip suffices)
        self.input_faces_card_manager = CardManager(
            self.inputFacesList,
            layout_mode=CardLayoutMode.SQUARE_1_1,
            show_text=False,
            size_combo=self.inputFacesSizeComboBox,
            parent=self,
        )
        self.theme_changed.connect(self.input_faces_card_manager.refresh_theme)

        # Dock-level drag-and-drop
        container.setAcceptDrops(True)
        self._input_faces_dock_drop_filter = DockDropEventFilter(
            partial(input_faces_list_actions.handle_dropped_input_face_paths, self),
            parent=self.input_Faces_DockWidget,
        )
        self.input_Faces_DockWidget.installEventFilter(
            self._input_faces_dock_drop_filter
        )
        container.installEventFilter(self._input_faces_dock_drop_filter)

        # List signals
        self.inputFacesList.pathsDropped.connect(
            partial(input_faces_list_actions.handle_dropped_input_face_paths, self)
        )
        self.inputFacesList.itemClicked.connect(
            partial(input_faces_list_actions.on_input_face_item_clicked, self)
        )
        self.inputFacesList.setContextMenuPolicy(
            QtCore.Qt.ContextMenuPolicy.CustomContextMenu
        )
        self.inputFacesList.customContextMenuRequested.connect(
            partial(input_faces_list_actions.show_input_faces_context_menu, self)
        )
        self.inputFacesSubfoldersCheckBox.toggled.connect(
            partial(input_faces_list_actions.on_input_faces_subfolders_toggled, self)
        )

    def _initialize_input_faces_list_widgets(self):
        """Wire up the input faces search box, sort controls and filters."""
        self.inputFacesSearchBox.textChanged.connect(
            partial(input_faces_list_actions.update_input_faces_search_reset, self)
        )
        self.inputFacesSearchResetButton.setEnabled(False)
        self.inputFacesSearchResetButton.clicked.connect(self.inputFacesSearchBox.clear)

        self.inputFacesSortComboBox.clear()
        for item_text, item_sort_mode in sortable_widgets.IMAGE_SORT_COMBOBOX_ITEMS:
            self.inputFacesSortComboBox.addItem(item_text, item_sort_mode)
        self.inputFacesSortComboBox.setCurrentIndex(0)
        self.inputFacesList.setSortingMode(self.inputFacesSortComboBox.currentData())
        self.inputFacesSortComboBox.currentIndexChanged.connect(
            partial(input_faces_list_actions.sort_input_faces, self)
        )
        self.sortInputFacesDirectionButton.toggled.connect(
            partial(input_faces_list_actions.sort_input_faces, self)
        )

        self.inputFacesFilterMenuButton.setCheckable(True)
        self.inputFacesFilterMenuButton.setChecked(False)
        self.inputFacesFilterMenuButton.clicked.connect(
            partial(input_faces_list_actions.toggle_input_faces_filters_sorting, self)
        )
        input_faces_list_actions.toggle_input_faces_filters_sorting(self)

        for slider, spinbox in (
            (self.inputFacesWidthSlider, self.inputFacesWidthSpinBox),
            (self.inputFacesHeightSlider, self.inputFacesHeightSpinBox),
        ):
            slider.valueChanged.connect(
                partial(input_faces_list_actions.sort_input_faces, self)
            )
            slider.valueChanged.connect(
                partial(
                    target_videos_list_actions._set_value_blocking_signals,
                    slider,
                    spinbox,
                )
            )
            spinbox.valueChanged.connect(
                partial(
                    target_videos_list_actions._set_value_blocking_signals,
                    spinbox,
                    slider,
                )
            )
            spinbox.valueChanged.connect(
                partial(input_faces_list_actions.sort_input_faces, self)
            )

    def _initialize_target_videos_list_widgets(self):
        """Wire up the target media search box, sort controls and filters."""
        # Search
        self.targetVideosSearchBox.textChanged.connect(
            partial(filter_actions.filter_target_videos, self)
        )
        self.targetVideosSearchBox.textChanged.connect(
            partial(target_videos_list_actions.update_target_videos_search_reset, self)
        )
        self.targetVideosSearchResetButton.setEnabled(False)
        self.targetVideosSearchResetButton.clicked.connect(
            self.targetVideosSearchBox.clear
        )

        # Sorting
        self.targetVideosSortComboBox.clear()
        for item_text, item_sort_mode in sortable_widgets.initialize_combobox_items:
            self.targetVideosSortComboBox.addItem(item_text, item_sort_mode)
        self.targetVideosSortComboBox.setCurrentIndex(0)
        self.targetVideosList.setSortingMode(
            self.targetVideosSortComboBox.currentData()
        )
        self.targetVideosSortComboBox.currentIndexChanged.connect(
            partial(target_videos_list_actions.sort_target_videos, self)
        )
        self.sortTargetVideosDirectionButton.toggled.connect(
            partial(target_videos_list_actions.sort_target_videos, self)
        )

        # Filters: the button now toggles the filter row instead of opening a menu
        self.targetVideosFilterMenuButton.setCheckable(True)
        self.targetVideosFilterMenuButton.setChecked(False)
        self.targetVideosFilterMenuButton.clicked.connect(
            partial(
                target_videos_list_actions.toggle_target_video_filters_sorting, self
            )
        )
        target_videos_list_actions.toggle_target_video_filters_sorting(self)

        for checkbox in (
            self.targetVideosFilterImagesCheckBox,
            self.targetVideosFilterVideosCheckBox,
            self.targetVideosFilterWebcamsCheckBox,
        ):
            checkbox.toggled.connect(partial(filter_actions.filter_target_videos, self))
        self.targetVideosFilterWebcamsCheckBox.toggled.connect(
            partial(list_view_actions.load_target_webcams, self)
        )

        # Minimum dimension filters: keep each slider and its spin box in step
        for slider, spinbox in (
            (self.targetVideosWidthSlider, self.targetVideosWidthSpinBox),
            (self.targetVideosHeightSlider, self.targetVideosHeightSpinBox),
        ):
            slider.valueChanged.connect(
                partial(target_videos_list_actions.sort_target_videos, self)
            )
            slider.valueChanged.connect(
                partial(
                    target_videos_list_actions._set_value_blocking_signals,
                    slider,
                    spinbox,
                )
            )
            spinbox.valueChanged.connect(
                partial(
                    target_videos_list_actions._set_value_blocking_signals,
                    spinbox,
                    slider,
                )
            )
            # The sync above blocks the slider's signals, so the spin box has to
            # ask for the re-filter itself.
            spinbox.valueChanged.connect(
                partial(target_videos_list_actions.sort_target_videos, self)
            )

    def update_denoiser_controls_visibility_for_pass(
        self, pass_suffix: str, current_mode_text: str
    ):
        """
        Updates visibility of denoiser controls for a specific pass (Before, AfterFirst, After)
        based on the provided current_mode_text.
        """
        current_mode = current_mode_text  # Use the passed text directly

        # Define widget names based on the pass_suffix
        single_step_slider_name = f"DenoiserSingleStepTimestepSlider{pass_suffix}"
        ddim_steps_slider_name = f"DenoiserDDIMStepsSlider{pass_suffix}"
        cfg_scale_slider_name = f"DenoiserCFGScaleDecimalSlider{pass_suffix}"

        # Get widget instances from self.parameter_widgets
        single_step_widget = self.parameter_widgets.get(single_step_slider_name)
        ddim_steps_widget = self.parameter_widgets.get(ddim_steps_slider_name)
        cfg_scale_widget = self.parameter_widgets.get(cfg_scale_slider_name)

        # Helper to set visibility for a widget and its associated label and reset button
        def set_widget_visibility(widget_instance, is_visible):
            if widget_instance:
                common_widget_actions.set_parameter_row_visibility(
                    widget_instance, is_visible
                )

        # Set visibility for Single Step controls
        is_single_step_mode = current_mode == DENOISER_MODE_SINGLE_STEP
        set_widget_visibility(single_step_widget, is_single_step_mode)

        # Set visibility for Full Restore (DDIM / DPM++ 2M) controls
        is_full_restore_mode = current_mode in DENOISER_FULL_RESTORE_MODES
        set_widget_visibility(ddim_steps_widget, is_full_restore_mode)
        set_widget_visibility(cfg_scale_widget, is_full_restore_mode)

    def _populate_model_file_selection_widget(
        self, widget_name: str, scan_dir: Path, prefix: str, ext: str
    ):
        """Helper that scans scan_dir for files matching prefix+ext, populates a SelectionBox widget."""
        model_files = []
        if scan_dir.exists() and scan_dir.is_dir():
            for f_path in scan_dir.iterdir():
                if f_path.is_file():
                    f_name = f_path.name
                    if (not prefix or f_name.startswith(prefix)) and f_name.endswith(
                        ext
                    ):
                        model_files.append(f_name)
        model_files.sort()

        selection_widget = self.parameter_widgets.get(widget_name)
        if selection_widget and isinstance(
            selection_widget, widget_components.SelectionBox
        ):
            current_selection = self.control.get(widget_name)
            prev_blocked = selection_widget.blockSignals(True)
            try:
                selection_widget.clear()
                if model_files:
                    selection_widget.addItems(model_files)
                    if not current_selection or current_selection not in model_files:
                        new_selection = model_files[0]
                        self.control[widget_name] = new_selection
                        selection_widget.setCurrentText(new_selection)
                    else:
                        selection_widget.setCurrentText(current_selection)
                else:
                    placeholder = f"No {ext.lstrip('.')} models found"
                    selection_widget.addItem(placeholder)
                    self.control[widget_name] = ""
                    selection_widget.setCurrentText(placeholder)
            finally:
                selection_widget.blockSignals(prev_blocked)

    def _populate_denoiser_unet_models(self):
        self._populate_model_file_selection_widget(
            widget_name="DenoiserUNetModelSelection",
            scan_dir=self.actual_models_dir_path,
            prefix="ref_ldm_unet_",
            ext=".onnx",
        )

    def _populate_reference_kv_tensors(self):
        kv_tensors_dir = self.actual_models_dir_path / "reference_kv_data"
        self._populate_model_file_selection_widget(
            widget_name="ReferenceKVTensorsSelection",
            scan_dir=kv_tensors_dir,
            prefix="",
            ext=".pt",
        )

    def handle_reference_kv_file_change(self, new_kv_file_name: str):
        self.control["ReferenceKVTensorsSelection"] = new_kv_file_name
        self.previous_kv_file_selection = new_kv_file_name
        new_kv_tensors_map = None
        if new_kv_file_name and new_kv_file_name not in (
            "No pt models found",
            "No K/V tensor files found",
        ):
            kv_file_path = (
                self.actual_models_dir_path / "reference_kv_data" / new_kv_file_name
            )
            if kv_file_path.exists():
                try:
                    self.model_loading_signal.emit()
                    kv_payload = torch.load(
                        kv_file_path, map_location="cpu", weights_only=True
                    )
                    new_kv_tensors_map = (
                        kv_payload.get("kv_map")
                        if isinstance(kv_payload, dict)
                        else None
                    )
                    if new_kv_tensors_map:
                        from app.processors.face_denoiser import (
                            KV_ALIGNMENT_KEY,
                            KV_ALIGNMENT_VERSION,
                        )

                        kv_align = kv_payload.get(KV_ALIGNMENT_KEY)
                        if kv_align != KV_ALIGNMENT_VERSION:
                            print(
                                f"[WARN] Loaded legacy K/V tensor file '{new_kv_file_name}' "
                                f"(missing '{KV_ALIGNMENT_VERSION}' alignment tag). "
                                "Re-extract from source photos for optimal FFHQ ReF-LDM alignment."
                            )
                        print(
                            f"[INFO] Successfully loaded K/V map from {new_kv_file_name} for {len(new_kv_tensors_map)} layers."
                        )
                    else:
                        print(f"[WARN] 'kv_map' not found in {new_kv_file_name}.")
                        new_kv_tensors_map = None
                    self.model_loaded_signal.emit()
                except Exception as e:
                    print(f"[ERROR] Error loading K/V tensor file {kv_file_path}: {e}")
                    new_kv_tensors_map = None
                    self.model_loaded_signal.emit()
            else:
                print(f"[ERROR] K/V tensor file not found: {kv_file_path}")
        with self.models_processor.model_lock:
            self.current_kv_tensors_map = new_kv_tensors_map

        denoiser_enabled_before = self.control.get(
            "DenoiserUNetEnableBeforeRestorersToggle", False
        )
        denoiser_enabled_after_first = self.control.get(
            "DenoiserAfterFirstRestorerToggle", False
        )
        denoiser_enabled_after = self.control.get("DenoiserAfterRestorersToggle", False)

        if (
            denoiser_enabled_before
            or denoiser_enabled_after_first
            or denoiser_enabled_after
        ):
            if new_kv_file_name:
                common_widget_actions.refresh_frame(self)

    @QtCore.Slot(str, str)
    def show_build_dialog(self, title, text):
        """
        Slot to show or update the TensorRT build progress dialog.
        This function is guaranteed to run in the main GUI thread.
        """
        # During a batch build driven by TrtEngineManagerDialog, route lazy-build
        # stage text to the manager's inline progress UI instead of popping up a
        # competing modal QProgressDialog.
        batch_hooks = getattr(
            getattr(self, "models_processor", None), "_batch_build_callbacks", None
        )
        if isinstance(batch_hooks, dict):
            on_stage = batch_hooks.get("on_stage")
            if callable(on_stage):
                first_line = str(text or title).splitlines()[0].strip()
                on_stage(first_line or str(title))
            return

        if self.build_progress_dialog:
            self.build_progress_dialog.setWindowTitle(title)
            self.build_progress_dialog.setLabelText(text)
            self.build_progress_dialog.show()
            # Force the GUI to update immediately
            QtCore.QCoreApplication.processEvents()

    @QtCore.Slot()
    def hide_build_dialog(self):
        """
        Slot to hide the TensorRT build progress dialog.
        This function is guaranteed to run in the main GUI thread.
        """
        batch_hooks = getattr(
            getattr(self, "models_processor", None), "_batch_build_callbacks", None
        )
        if isinstance(batch_hooks, dict):
            return
        if self.build_progress_dialog:
            self.build_progress_dialog.close()

    def open_trt_engine_manager_dialog(self, *, initial_setup: bool = False) -> None:
        """Open the Models -> TensorRT Engine Manager dialog safely."""
        if video_control_actions.block_if_issue_scan_active(
            self, "open the TensorRT Engine Manager"
        ):
            return
        if getattr(self, "video_processor", None) is not None and getattr(
            self.video_processor, "processing", False
        ):
            self.video_processor.stop_processing()

        from app.ui.widgets.trt_engine_manager_dialog import TrtEngineManagerDialog

        dialog = TrtEngineManagerDialog(self, initial_setup=initial_setup, parent=self)
        try:
            dialog.exec()
        finally:
            dialog.deleteLater()
        common_widget_actions.update_gpu_memory_progressbar(self)

    def open_trt_engines_folder(self) -> None:
        """Open the root tensorrt-engines cache folder in the system file explorer."""
        import os

        cache_dir = os.path.abspath(self.models_processor.get_base_tensorrt_cache_dir())
        os.makedirs(cache_dir, exist_ok=True)
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(cache_dir))

    def _prompt_initial_trt_engine_setup(self, selected_provider: str) -> None:
        """On a clean workspace with TensorRT selected, offer to pre-build engines."""
        if selected_provider not in ("TensorRT", "TensorRT-Engine"):
            return

        box = QtWidgets.QMessageBox(self)
        box.setIcon(QtWidgets.QMessageBox.Icon.Question)
        box.setWindowTitle("TensorRT Engine Setup")
        box.setText(f"You selected '{selected_provider}' as your execution provider.")
        box.setInformativeText(
            "Would you like to open the Models TensorRT Engine Manager now to "
            "review FP16/FP32 precision settings and pre-build your TensorRT engines?\n\n"
            "You can also skip this and let engines build on demand later, or open "
            "Models → TensorRT Engine Manager at any time."
        )
        btn_open = box.addButton(
            "Open Engine Manager", QtWidgets.QMessageBox.ButtonRole.AcceptRole
        )
        box.addButton("Skip for Now", QtWidgets.QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(btn_open)
        box.exec()

        if box.clickedButton() == btn_open:
            self.open_trt_engine_manager_dialog(initial_setup=True)

    def _check_trt_engines_on_startup(self) -> bool:
        """Prompt at launch if TensorRT is active and cached engines need attention.

        Runs at most once per launch, BEFORE workspace input faces or primary
        models load. Detects outdated/incompatible engines (ORT, TRT, or GPU SM
        mismatch), legacy caches in the old ``tensorrt-engines/`` layout, and
        untagged caches in precision subfolders.

        Returns:
            True if a startup prompt was displayed to the user, False otherwise.
        """
        if getattr(self, "_trt_startup_audit_done", False):
            return False

        mp = getattr(self, "models_processor", None)
        if mp is None or getattr(mp, "provider_name", None) not in (
            "TensorRT",
            "TensorRT-Engine",
            trt_rtx.PROVIDER_NAME,  # many models stay on TensorRT there
        ):
            return False

        self._trt_startup_audit_done = True
        scanner = getattr(mp, "scan_tensorrt_engine_cache", None)
        if not callable(scanner):
            return False

        try:
            audit = scanner()
        except Exception as exc:
            print(f"[WARN] Startup TensorRT engine audit failed: {exc}")
            return False

        if not getattr(audit, "needs_attention", False):
            return False
        if (
            mp.provider_name == trt_rtx.PROVIDER_NAME
            and not audit.orphan_legacy_files
            and all(
                entry.model_name in trt_rtx_models
                for entry in (*audit.outdated_entries, *audit.all_migration_candidates)
            )
        ):
            return False  # engines this provider does not use

        bullets: list[str] = []
        if audit.outdated_entries:
            sample_reasons = list(
                dict.fromkeys(
                    e.compatibility.reason
                    for e in audit.outdated_entries
                    if e.compatibility.reason
                )
            )[:2]
            detail = f" ({'; '.join(sample_reasons)})" if sample_reasons else ""
            bullets.append(
                f"• {len(audit.outdated_entries)} cached engine(s) are incompatible "
                f"with the current environment{detail} and need rebuilding."
            )
        if audit.legacy_entries or audit.orphan_legacy_files:
            legacy_count = len(audit.legacy_entries)
            if legacy_count > 0:
                bullets.append(
                    f"• {legacy_count} legacy engine(s) in the old tensorrt-engines/ "
                    "folder can be migrated into engine-fp16 / engine-bf16 / engine-fp32."
                )
            elif audit.orphan_legacy_files:
                bullets.append(
                    f"• {len(audit.orphan_legacy_files)} leftover legacy cache file(s) "
                    "were found in the old tensorrt-engines/ folder."
                )
        if audit.untagged_in_precision_entries:
            bullets.append(
                f"• {len(audit.untagged_in_precision_entries)} existing engine(s) in "
                "precision folders are missing ORT/TRT version tags (can be verified "
                "and tagged or rebuilt)."
            )

        box = QtWidgets.QMessageBox(self)
        box.setIcon(
            QtWidgets.QMessageBox.Icon.Warning
            if audit.has_outdated
            else QtWidgets.QMessageBox.Icon.Information
        )
        box.setWindowTitle("TensorRT Engines Need Attention")
        box.setText(
            f"TensorRT engine cache check ({audit.current_env.format_summary()})"
        )
        box.setInformativeText(
            "\n".join(bullets)
            + "\n\nOpen the TensorRT Engine Manager now to migrate, tag, or rebuild "
            "them?\n\nIf you skip for now, any model loaded at runtime will "
            "automatically rebuild with a progress notice."
        )
        btn_open = box.addButton(
            "Open Engine Manager", QtWidgets.QMessageBox.ButtonRole.AcceptRole
        )
        box.addButton("Skip for Now", QtWidgets.QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(btn_open)
        box.exec()

        if box.clickedButton() == btn_open:
            self.open_trt_engine_manager_dialog(initial_setup=False)
        return True

    def __init__(self, gpu_id=0):
        super().__init__()
        self.gpu_id = gpu_id
        self._trt_startup_audit_done = False
        self.setupUi(self)
        self._base_window_title = self.windowTitle()
        self.initialize_variables()
        self._apply_runtime_window_title()
        self.initialize_widgets()
        if os.environ.get("VISOMASTER_RESUME_RECORDING") == "1":
            save_load_actions.load_last_workspace_appearance(self, restore_layout=True)
        else:
            self.load_last_workspace()

    @QtCore.Slot(list)
    def handle_unload_request(self, model_names: list):
        """Unloads models requested by a worker thread, keeping essential ones."""
        active_swappers: set[str] = set()
        param_sources = list((getattr(self, "parameters", None) or {}).values())
        current_params = getattr(self, "current_widget_parameters", None)
        if current_params:
            param_sources.append(current_params)

        for params in param_sources:
            if not params:
                continue
            primary_swapper = params.get("SwapModelSelection")
            if primary_swapper:
                active_swappers.add(primary_swapper)
            if params.get("SecondarySwapperEnableToggle", False):
                secondary_swapper = params.get("SecondarySwapModelSelection")
                if secondary_swapper:
                    active_swappers.add(secondary_swapper)

        if not active_swappers:
            active_swappers.add("Inswapper128")

        active_arcface_models: set[str] = set()
        for swapper_name in active_swappers:
            arcface_model = self.function_worker.get_arcface_model(swapper_name)
            if arcface_model:
                active_arcface_models.add(arcface_model)
                # Special case: CSCS uses two models, keep both if it's active
                if arcface_model == "CSCSArcFace":
                    active_arcface_models.add("CSCSIDArcFace")

        print(f"[INFO] Unload request for: {model_names}")
        print(f"[INFO] Keeping active models: {sorted(active_arcface_models)}")

        for model_name in model_names:
            # Do not unload the recognition model for any active swapper
            if model_name in active_arcface_models:
                continue

            self.models_processor.unload_model(model_name)

        # After unloading, refresh the VRAM display
        common_widget_actions.update_gpu_memory_progressbar(self)

    def cancel_pending_dock_state_restore(self) -> None:
        self._pending_dock_state_generation += 1
        self._pending_dock_state = None
        self._pending_dock_state_reapply_queued = False

    def _apply_dock_state_once(self, dock_state: QtCore.QByteArray) -> None:
        self._applying_dock_state = True
        try:
            self.restoreState(dock_state)
            self._refresh_panel_visibility_state_from_widgets()
        finally:
            self._applying_dock_state = False

    def _is_window_settled_for_dock_restore(self) -> bool:
        if not self.isVisible():
            return False
        screen = self.screen() or QtWidgets.QApplication.primaryScreen()
        if self._pending_dock_state_expect_fullscreen:
            if not self.isFullScreen():
                return False
            if screen is not None:
                return self.width() >= screen.geometry().width() - 64
            return True
        if self._pending_dock_state_expect_maximized:
            if not self.isMaximized():
                return False
            if screen is not None:
                return self.width() >= screen.availableGeometry().width() - 64
            return True
        if self.isMaximized() or self.isFullScreen():
            return False
        exp_w = self._pending_dock_state_expected_width
        if isinstance(exp_w, int) and exp_w > 0:
            target_w = exp_w
            if screen is not None:
                target_w = min(exp_w, screen.availableGeometry().width())
            return self.width() >= target_w - 64
        return True

    def _queue_pending_dock_state_reapply(self, gen: int, delay_ms: int = 0) -> None:
        if delay_ms == 0:
            if self._pending_dock_state_reapply_queued:
                return
            self._pending_dock_state_reapply_queued = True

        def _callback():
            if delay_ms == 0:
                self._pending_dock_state_reapply_queued = False
            self._run_pending_dock_state_reapply(gen)

        QtCore.QTimer.singleShot(delay_ms, _callback)

    def _run_pending_dock_state_reapply(self, gen: int) -> None:
        if (
            gen != self._pending_dock_state_generation
            or self._pending_dock_state is None
            or not isValid(self)
        ):
            return
        if not self.isVisible():
            return
        settled = self._is_window_settled_for_dock_restore()
        timed_out = time.monotonic() >= self._pending_dock_state_deadline
        if not settled and not timed_out:
            self._queue_pending_dock_state_reapply(gen, delay_ms=50)
            return
        pending = self._pending_dock_state
        self._pending_dock_state = None
        self._pending_dock_state_reapply_queued = False
        self._apply_dock_state_once(pending)

    def schedule_dock_state_restore(
        self,
        dock_state: QtCore.QByteArray,
        *,
        expect_maximized: bool = False,
        expect_fullscreen: bool = False,
        expected_width: int | None = None,
    ) -> None:
        if not dock_state:
            self.cancel_pending_dock_state_restore()
            return
        self._pending_dock_state_generation += 1
        gen = self._pending_dock_state_generation
        self._pending_dock_state = QtCore.QByteArray(dock_state)
        self._pending_dock_state_expect_maximized = bool(expect_maximized)
        self._pending_dock_state_expect_fullscreen = bool(expect_fullscreen)
        self._pending_dock_state_expected_width = (
            int(expected_width)
            if isinstance(expected_width, (int, float)) and expected_width > 0
            else None
        )
        self._pending_dock_state_deadline = time.monotonic() + 1.5
        self._pending_dock_state_reapply_queued = False
        self._apply_dock_state_once(self._pending_dock_state)
        self._queue_pending_dock_state_reapply(gen, delay_ms=0)

    def showEvent(self, event: QtGui.QShowEvent):
        super().showEvent(event)
        if self._pending_dock_state is not None and not self._applying_dock_state:
            self._pending_dock_state_deadline = max(
                self._pending_dock_state_deadline, time.monotonic() + 1.5
            )
            self._queue_pending_dock_state_reapply(
                self._pending_dock_state_generation, delay_ms=0
            )

    def resizeEvent(self, event: QtGui.QResizeEvent):
        # print("[INFO] Called resizeEvent()")
        super().resizeEvent(event)
        self._queue_media_controls_balance()
        # Call the method to fit the image to the view whenever the window resizes
        pixmap_item = graphics_view_actions.get_display_pixmap_item(self)
        if pixmap_item:
            # Set the scene rectangle to the bounding rectangle of the pixmap
            scene_rect = pixmap_item.boundingRect()
            self.graphicsViewFrame.setSceneRect(scene_rect)
            graphics_view_actions.fit_image_to_view(self, pixmap_item, scene_rect)
        self._sync_theatre_base_window_snapshot()
        if self._pending_dock_state is not None and not self._applying_dock_state:
            self._queue_pending_dock_state_reapply(
                self._pending_dock_state_generation, delay_ms=0
            )

    def moveEvent(self, event: QtGui.QMoveEvent):
        super().moveEvent(event)
        self._sync_theatre_base_window_snapshot()

    def changeEvent(self, event: QtCore.QEvent):
        super().changeEvent(event)
        if event.type() == QtCore.QEvent.Type.WindowStateChange:
            self.is_full_screen = self.isFullScreen()
            self._sync_theatre_base_window_snapshot()
            if self._pending_dock_state is not None and not self._applying_dock_state:
                self._queue_pending_dock_state_reapply(
                    self._pending_dock_state_generation, delay_ms=0
                )

    def _sync_theatre_base_window_snapshot(self):
        if not getattr(self, "is_theatre_mode", False):
            return

        if self.isFullScreen():
            if getattr(self, "_theatre_forced_fullscreen", False):
                return
            restore_geometry = getattr(self, "_fullscreen_restore_geometry", None)
            self._was_custom_fullscreen = True
            self._was_maximized = False
            self._was_normal_geometry = (
                restore_geometry
                if restore_geometry is not None
                else self.normalGeometry()
            )
            return

        self._was_custom_fullscreen = False
        if self.isMaximized():
            self._was_maximized = True
            self._was_normal_geometry = self.normalGeometry()
        else:
            self._was_maximized = False
            self._was_normal_geometry = self.geometry()

    def eventFilter(self, watched, event):
        media_viewport = getattr(self, "mediaControlsViewportWidget", None)
        scan_viewport = getattr(self, "scanControlsContainer", None)
        if (
            watched is not None
            and (watched is media_viewport or watched is scan_viewport)
            and event.type() == QtCore.QEvent.Type.Resize
        ):
            self._queue_media_controls_balance()
        return super().eventFilter(watched, event)

    def _queue_media_controls_balance(self):
        if getattr(self, "_media_controls_balance_queued", False):
            return
        self._media_controls_balance_queued = True

        def _run_balance():
            self._media_controls_balance_queued = False
            self._sync_media_controls_balance()

        QtCore.QTimer.singleShot(0, _run_balance)

    def _apply_runtime_window_title(self):
        base_title = getattr(self, "_base_window_title", self.windowTitle())
        self.app_display_metadata = get_app_display_metadata(
            self.project_root_path, base_title
        )
        self.setWindowTitle(self.app_display_metadata.window_title)

    def keyPressEvent(self, event):
        match event.key():
            case QtCore.Qt.Key_Escape:
                if getattr(self, "is_theatre_mode", False) and self.control.get(
                    "TheatreModeUsesFullscreenToggle", False
                ):
                    video_control_actions.toggle_theatre_mode(self)
                elif self.isFullScreen():
                    video_control_actions.view_fullscreen(self)
                elif getattr(self, "is_theatre_mode", False):
                    video_control_actions.toggle_theatre_mode(self)
            case QtCore.Qt.Key_F11:
                video_control_actions.view_fullscreen(self)
            case QtCore.Qt.Key_T:
                video_control_actions.toggle_theatre_mode(self)
            case QtCore.Qt.Key_V:
                video_control_actions.advance_video_slider_by_n_frames(self, n=1)
            case QtCore.Qt.Key_C:
                video_control_actions.rewind_video_slider_by_n_frames(self, n=1)
            case QtCore.Qt.Key_D:
                video_control_actions.advance_video_slider_by_n_frames(self)
            case QtCore.Qt.Key_A:
                video_control_actions.rewind_video_slider_by_n_frames(self)
            case QtCore.Qt.Key_Z:
                self.videoSeekSlider.setValue(0)
            case QtCore.Qt.Key_Space:
                self.buttonMediaPlay.click()
            case QtCore.Qt.Key_R:
                self.buttonMediaRecord.click()
            case QtCore.Qt.Key_F:
                if event.modifiers() & QtCore.Qt.KeyboardModifier.AltModifier:
                    video_control_actions.remove_video_slider_marker(self)
                else:
                    video_control_actions.add_video_slider_marker(self)
            case QtCore.Qt.Key_W:
                video_control_actions.move_slider_to_nearest_marker(self, "next")
            case QtCore.Qt.Key_Q:
                video_control_actions.move_slider_to_nearest_marker(self, "previous")
            case QtCore.Qt.Key_S:
                self.swapfacesButton.click()

    def closeEvent(self, event):
        print("[INFO] MainWindow: closeEvent called.")

        job_processor = getattr(self, "job_processor", None)
        cancelled_job = None
        if (
            job_processor
            and job_processor.isRunning()
            and hasattr(job_processor, "request_cancel")
        ):
            job_processor.request_cancel(
                "Application window closed.", stop_processing=False
            )
            cancelled_job = job_processor

        # Stop auto-watch timers / watchers first so no new folder scans trigger during shutdown
        for timer_attr in (
            "_target_folder_watch_timer",
            "_target_folder_poll_timer",
            "_model_loading_timer",
        ):
            timer = getattr(self, timer_attr, None)
            if timer is not None and hasattr(timer, "stop"):
                try:
                    timer.stop()
                except Exception:
                    pass
        loading_dlg = getattr(self, "model_loading_dialog", None)
        if loading_dlg is not None and hasattr(loading_dlg, "close"):
            try:
                loading_dlg.close()
            except Exception:
                pass
        indicator = getattr(self, "loading_indicator", None)
        if indicator is not None:
            indicator.stop()
        cancel_restorer_update(self)
        mp = getattr(self, "models_processor", None)
        if mp is not None:
            cancel_ev = getattr(mp, "_build_cancel_event", None)
            if cancel_ev is not None and hasattr(cancel_ev, "set"):
                try:
                    cancel_ev.set()
                except Exception:
                    pass
            if hasattr(mp, "cancel_trt_build"):
                try:
                    mp.cancel_trt_build()
                except Exception:
                    pass
        close_restorer_updater(self)
        watcher = getattr(self, "_target_folder_watcher", None)
        if watcher is not None and hasattr(watcher, "directories"):
            try:
                for d in list(watcher.directories()):
                    watcher.removePath(d)
            except Exception:
                pass

        # Stop issue scanner worker if running (plus any timed-out retiring workers)
        scan_worker = getattr(self, "scan_issue_worker", None)
        retiring_scans = list(getattr(self, "_retiring_scan_workers", []) or [])
        all_scan_workers = [
            w for w in ([scan_worker] + retiring_scans) if w is not None
        ]
        for w in all_scan_workers:
            try:
                if hasattr(w, "cancel"):
                    w.cancel()
                elif hasattr(w, "requestInterruption"):
                    w.requestInterruption()
                if hasattr(w, "isRunning") and w.isRunning():
                    w.wait(5000)
            except Exception:
                pass
        if hasattr(self, "_retiring_scan_workers") and isinstance(
            self._retiring_scan_workers, list
        ):
            self._retiring_scan_workers.clear()

        if cancelled_job is not None:
            self.video_processor.stop_processing(refresh_current_frame=False)

        # Stop active and retiring job processor threads if running
        job_procs = []
        job_proc = getattr(self, "job_processor", None)
        if job_proc is not None:
            job_procs.append(job_proc)
        retiring_jobs = getattr(self, "_retiring_job_processors", None)
        if isinstance(retiring_jobs, list):
            for jp in list(retiring_jobs):
                if jp is not None and jp not in job_procs:
                    job_procs.append(jp)
        for jp in job_procs:
            try:
                if jp is not cancelled_job:
                    if hasattr(jp, "request_cancel"):
                        jp.request_cancel("Application closing.")
                    elif hasattr(jp, "requestInterruption"):
                        jp.requestInterruption()
                if hasattr(jp, "isRunning") and jp.isRunning():
                    jp.wait(5000)
            except Exception:
                pass
        if isinstance(retiring_jobs, list):
            retiring_jobs.clear()
        snap_path = getattr(self, "workspace_snapshot_before_batch", None)
        if snap_path is not None and not isinstance(snap_path, dict):
            import os

            if isinstance(snap_path, (str, os.PathLike)):
                try:
                    os.unlink(snap_path)
                except OSError:
                    pass
                self.workspace_snapshot_before_batch = None

        # Close auxiliary embedding editor window if open
        emb_editor = getattr(self, "embedding_editor_window", None)
        if emb_editor is not None and hasattr(emb_editor, "close"):
            try:
                emb_editor.close()
            except Exception:
                pass

        list_view_actions.stop_filter_workers(self)
        if cancelled_job is None:
            self.video_processor.stop_processing(refresh_current_frame=False)
        thumb_track = getattr(self, "thumbnailTrack", None)
        if thumb_track is None:
            tl = getattr(self, "timelineContainer", None)
            thumb_track = (
                getattr(tl, "thumbnail_track", None) if tl is not None else None
            )
        if thumb_track is not None and hasattr(thumb_track, "stop_workers"):
            thumb_track.stop_workers()
        list_view_actions.clear_stop_loading_input_media(self, clear_list=False)
        list_view_actions.clear_stop_loading_target_media(self, clear_list=False)
        list_view_actions.wait_for_retiring_loader_workers(self)
        face_set_actions.finish_writes(self)

        if self.quit_without_saving:
            print("[INFO] MainWindow: quitting without saving the workspace.")
        else:
            save_load_actions.save_current_workspace(
                self, str(self.last_workspace_path)
            )
        for list_attr in ("inputFacesList", "targetVideosList"):
            lw = getattr(self, list_attr, None)
            if lw is not None and hasattr(lw, "clear"):
                lw.clear()
        list_view_actions._dispose_target_media_buttons(self)
        if isinstance(getattr(self, "target_videos", None), dict):
            self.target_videos.clear()
        for face_btn in list((getattr(self, "input_faces", None) or {}).values()):
            try:
                face_btn.deleteLater()
            except Exception:
                pass
        if isinstance(getattr(self, "input_faces", None), dict):
            self.input_faces.clear()
        self.video_processor.join_and_clear_threads()
        # Optionally handle the event if needed
        event.accept()

    def _restore_target_folder_auto_watch(self) -> None:
        import os

        from app.ui.widgets.actions import list_view_actions

        enabled = bool(self.control.get("AutoLoadTargetFolderToggle", False))
        line = getattr(self, "targetVideosPathLineEdit", None)
        path = (line.text() or "").strip() if line is not None else ""
        if not path:
            path = (getattr(self, "last_target_media_folder_path", "") or "").strip()
        if enabled and path and os.path.isdir(path):
            if line is not None and not (line.text() or "").strip():
                line.setText(path)
                line.setToolTip(path)
        list_view_actions.set_target_folder_auto_watch(self, enabled)

    def load_last_workspace(self) -> None:
        """
        Loads the last used workspace if available.
        If no workspace is found (first launch or deleted config), prompts the user
        to select an Execution Provider to prevent unwanted TensorRT engine generation.
        """
        # Show the load workspace dialog if the file exists
        last_workspace_path = self.last_workspace_path
        auto_load_workspace_toggle = save_load_actions.load_last_workspace_appearance(
            self
        )
        if last_workspace_path.is_file():
            if auto_load_workspace_toggle:
                save_load_actions.load_saved_workspace(
                    self, str(last_workspace_path), is_startup=True
                )
            else:
                load_dialog = widget_components.LoadLastWorkspaceDialog(self)
                if load_dialog.exec_() == QtWidgets.QDialog.DialogCode.Accepted:
                    save_load_actions.load_saved_workspace(
                        self, str(last_workspace_path), is_startup=True
                    )
                else:
                    self._check_trt_engines_on_startup()
        else:
            # First launch or no workspace: Prompt for execution provider
            options = platform_support.available_execution_providers(self.gpu_id)
            default_index = options.index(platform_support.default_execution_provider())

            prompt = (
                "No previous workspace found.\n\n"
                "Please select your preferred execution provider."
            )
            # The TensorRT warning only makes sense where TensorRT is an option.
            if any(o.startswith("TensorRT") for o in options):
                prompt += (
                    "\n(Select 'CUDA' or 'CPU' to avoid generating TensorRT "
                    "engines on this launch):"
                )

            provider, ok = QtWidgets.QInputDialog.getItem(
                self,
                "Initial Setup: Execution Provider",
                prompt,
                options,
                default_index,
                False,  # Non-editable dropdown
            )

            if ok and provider:
                print(f"[INFO] Initial provider selected: {provider}")
                # 1. Update the control state
                self.control["ProvidersPrioritySelection"] = provider

                # 2. Update the corresponding UI widget if it has been instantiated
                provider_widget = self.parameter_widgets.get(
                    "ProvidersPrioritySelection"
                )
                if provider_widget and hasattr(provider_widget, "setCurrentText"):
                    provider_widget.setCurrentText(provider)

                # 3. Execute the function to apply the provider changes system-wide
                provider_applied = False
                try:
                    control_actions.change_execution_provider(self)
                    provider_applied = True
                except Exception as e:
                    print(
                        f"[ERROR] Failed to apply execution provider during startup: {e}"
                    )

                # 4. If TensorRT was chosen on a clean workspace, check for
                #    existing outdated/legacy engines first; otherwise offer
                #    the initial setup Engine Manager prompt.
                if provider_applied and provider in ("TensorRT", "TensorRT-Engine"):
                    if not self._check_trt_engines_on_startup():
                        self._prompt_initial_trt_engine_setup(provider)
                elif provider_applied and provider == trt_rtx.PROVIDER_NAME:
                    self._check_trt_engines_on_startup()

        # Re-populate and set current selection for dynamic widgets like DenoiserUNetModelSelection
        self._populate_denoiser_unet_models()
        self._populate_reference_kv_tensors()
        # Resume target-folder auto-watch if it was left enabled
        self._restore_target_folder_auto_watch()

    def register_parameter_section(
        self,
        section_id: str,
        section_widget: widget_components.CollapsibleSection,
    ):
        self.parameter_sections[section_id] = section_widget
        expanded = self.parameter_section_states.get(section_id, True)
        self.parameter_section_states[section_id] = expanded
        section_widget.set_expanded(expanded, animate=False, update_state=False)

    def apply_parameter_section_states(
        self, section_states: dict[str, bool] | None = None
    ):
        if section_states is None:
            for section_id, section_widget in self.parameter_sections.items():
                self.parameter_section_states[section_id] = True
                section_widget.set_expanded(True, animate=False, update_state=False)
            return

        for section_id, expanded in section_states.items():
            self.parameter_section_states[section_id] = bool(expanded)

        for section_id, section_widget in self.parameter_sections.items():
            expanded = bool(section_states.get(section_id, True))
            self.parameter_section_states[section_id] = expanded
            section_widget.set_expanded(expanded, animate=False, update_state=False)

    @QtCore.Slot(bool)
    def _on_faces_panel_toggled(self, checked: bool):
        """
        Handles the visibility toggle of the Faces Panel.
        Moves the list and buttons safely using Qt's automatic layout reparenting.
        """
        if checked:
            if getattr(self, "_rightFacesStrip", None):
                self._restore_faces_strip_to_panel()
        else:
            self._ensure_right_faces_strip()
            self._move_faces_strip_to_right()

    @staticmethod
    def _set_compact_control_font(widget):
        # Set the size at the widget level so the application theme cannot
        # restore the larger font and force the dock or toolbar wider again.
        widget.setStyleSheet(widget.styleSheet() + "\nfont-size: 11px;")

    def _normalize_media_control_button_sizes(self):
        """Apply a consistent preferred size to the centered media controls."""
        play_size = self.buttonMediaPlay.sizeHint()
        if not play_size.isValid():
            return

        target_height = play_size.height()
        transport_icon_size = QtCore.QSize(22, 22)
        marker_icon_size = QtCore.QSize(20, 20)
        utility_icon_size = QtCore.QSize(22, 22)

        transport_buttons = [
            self.frameRewindButton,
            self.buttonMediaRecord,
            self.buttonMediaPlay,
            self.frameAdvanceButton,
        ]
        marker_buttons = [
            self.addMarkerButton,
            self.removeMarkerButton,
            self.previousMarkerButton,
            self.nextMarkerButton,
        ]
        icon_utility_buttons = [
            self.liveSoundButton,
            self.viewFullScreenButton,
            self.theatreModeButton,
        ]
        text_utility_buttons = [
            getattr(self, "scanToolsToggleButton", None),
            getattr(self, "screenshotMenuButton", None),
            getattr(self, "faceLikenessButton", None),
        ]

        def style(buttons, min_width, icon_size=None):
            for button in buttons:
                button.setFixedHeight(target_height)
                button.setFixedWidth(min_width(button))
                size_policy = button.sizePolicy()
                size_policy.setHorizontalPolicy(QtWidgets.QSizePolicy.Minimum)
                size_policy.setVerticalPolicy(QtWidgets.QSizePolicy.Fixed)
                button.setSizePolicy(size_policy)
                if icon_size is not None:
                    button.setIconSize(icon_size)

        style(
            transport_buttons,
            lambda _b: transport_icon_size.width() + 12,
            transport_icon_size,
        )
        style(
            marker_buttons,
            lambda _b: marker_icon_size.width() + 12,
            marker_icon_size,
        )
        style(
            icon_utility_buttons,
            lambda b: (
                40
                if b in (self.liveSoundButton, self.theatreModeButton)
                else utility_icon_size.width() + 12
            ),
            utility_icon_size,
        )
        self.liveSoundButton.setIconSize(QtCore.QSize(24, 24))
        self.theatreModeButton.setIconSize(QtCore.QSize(28, 28))
        for button in text_utility_buttons:
            if button is None:
                continue
            button.ensurePolished()
            button.setMinimumSize(button.sizeHint())
            button.setFixedHeight(max(target_height, button.sizeHint().height()))

        self._sync_media_controls_balance()

    def _install_media_controls_layout(self):
        """Center the media controls in a single simple row."""
        if getattr(self, "_media_controls_layout_installed", False):
            return

        top_layout = self.horizontalLayoutMediaButtons

        while top_layout.count():
            item = top_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()

        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.setSpacing(0)

        (
            self.mediaControlsViewportWidget,
            self.mediaControlsCenterWidget,
            self.mediaControlsCenterLayout,
        ) = layout_actions.create_centered_toolbar(self.mediaLayout)
        self.mediaControlsViewportWidget.setObjectName("mediaControlsViewportWidget")
        self.mediaControlsCenterWidget.setObjectName("mediaControlsCenterWidget")
        self.mediaControlsViewportLayout = self.mediaControlsViewportWidget.layout()
        self.mediaControlsViewportWidget.installEventFilter(self)

        top_layout.addWidget(self.mediaControlsViewportWidget, 1)

        self.mediaControlsMainLayout = self.mediaControlsCenterLayout
        self.mediaControlsTransportLayout = self.mediaControlsMainLayout
        self.mediaControlsUtilityLayout = self.mediaControlsMainLayout

        for button in [
            self.addMarkerButton,
            self.removeMarkerButton,
            self.previousMarkerButton,
            self.nextMarkerButton,
            self.frameRewindButton,
            self.buttonMediaRecord,
            self.buttonMediaPlay,
            self.frameAdvanceButton,
            self.liveSoundButton,
            self.viewFullScreenButton,
            self.theatreModeButton,
        ]:
            button.show()
            self.mediaControlsMainLayout.addWidget(button)

        scan_tools_button = getattr(self, "scanToolsToggleButton", None)
        if scan_tools_button is not None:
            scan_tools_button.show()
            self.mediaControlsMainLayout.addWidget(scan_tools_button)

        self._media_controls_layout_installed = True
        self._queue_media_controls_balance()

    def _install_view_panel_toggle_actions(self):
        """Move the top panel toggle checkboxes into the View menu."""
        if getattr(self, "_view_panel_toggle_actions_installed", False):
            return

        panel_toggle_specs = [
            ("target_media", "TargetMediaCheckBox", "Target Videos/Images"),
            ("input_faces", "InputFacesCheckBox", "Input Faces"),
            ("jobs", "JobsCheckBox", "Job Manager"),
            ("faces", "facesPanelCheckBox", "Faces / Embeddings"),
            ("parameters", "parametersPanelCheckBox", "Parameters"),
        ]

        for panel_key, checkbox_attr, label in panel_toggle_specs:
            checkbox = getattr(self, checkbox_attr, None)
            if checkbox is None:
                continue

            checkbox.hide()
            self.panel_visibility_state[panel_key] = self._current_panel_visibility(
                panel_key
            )

            action = QtGui.QAction(label, self.menuView)
            action.setCheckable(True)
            action.setChecked(self.panel_visibility_state[panel_key])
            action.toggled.connect(
                lambda checked, key=panel_key: self._set_panel_visibility(key, checked)
            )

            setattr(self, f"actionViewToggle_{panel_key}", action)
            self.menuView.insertAction(self.actionView_Fullscreen_F11, action)

        self.menuView.insertSeparator(self.actionView_Fullscreen_F11)
        self.panelVisibilityCheckBoxLayout.setContentsMargins(0, 0, 0, 0)
        self.panelVisibilityCheckBoxLayout.setSpacing(0)
        self.panelVisibilityCheckBoxLayout.setSizeConstraint(
            QtWidgets.QLayout.SizeConstraint.SetMinimumSize
        )
        self.verticalLayout.removeItem(self.panelVisibilityCheckBoxLayout)
        self._install_panel_visibility_sync()
        self._view_panel_toggle_actions_installed = True

    def _install_view_navigation_actions(self):
        """Add viewport navigation and presentation actions to the View menu."""
        if getattr(self, "_view_navigation_actions_installed", False):
            return

        self.actionView_Fullscreen_F11.setText("Fullscreen\tF11")
        self.actionView_Fullscreen_F11.setCheckable(True)

        fit_action = QtGui.QAction("Fit to View", self.menuView)
        fit_action.setShortcut(QtGui.QKeySequence("Ctrl+0"))
        fit_action.setShortcutContext(QtCore.Qt.ShortcutContext.WindowShortcut)
        fit_action.triggered.connect(
            lambda: video_control_actions.fit_view_to_current_image(self)
        )

        zoom_100_action = QtGui.QAction("100% Zoom", self.menuView)
        zoom_100_action.setShortcut(QtGui.QKeySequence("Ctrl+1"))
        zoom_100_action.setShortcutContext(QtCore.Qt.ShortcutContext.WindowShortcut)
        zoom_100_action.triggered.connect(
            lambda: video_control_actions.zoom_current_image_100(self)
        )

        theatre_action = QtGui.QAction("Theatre Mode\tT", self.menuView)
        theatre_action.setCheckable(True)
        theatre_action.triggered.connect(
            lambda: video_control_actions.toggle_theatre_mode(self)
        )

        face_compare_action = QtGui.QAction("Face Compare", self.menuView)
        face_compare_action.setCheckable(True)
        face_compare_action.setShortcut(QtGui.QKeySequence("X"))
        face_compare_action.setShortcutContext(QtCore.Qt.ShortcutContext.WindowShortcut)
        face_compare_action.triggered.connect(
            lambda checked: (
                self._set_compare_mode("compare", checked),
                self._sync_viewer_menu_actions(),
            )
        )

        face_likeness_action = QtGui.QAction("Face Likeness Meter", self.menuView)
        face_likeness_action.setCheckable(True)
        face_likeness_action.triggered.connect(self._set_face_likeness_enabled)

        mask_actions = {}
        for option in self._get_mask_show_options():
            action = QtGui.QAction(
                self._mask_show_context_menu_label(option), self.menuView
            )
            action.setCheckable(True)
            action.triggered.connect(
                lambda checked, value=option: self._handle_viewer_mask_action(
                    value, checked
                )
            )
            mask_actions[option] = action

        self.actionView_FitToView = fit_action
        self.actionView_100Zoom = zoom_100_action
        self.actionView_TheatreMode = theatre_action
        self.actionView_FaceCompare = face_compare_action
        self.actionView_FaceLikeness = face_likeness_action
        self._view_mask_actions = mask_actions

        self.menuView.removeAction(self.actionView_Fullscreen_F11)
        self.menuView.addAction(self.actionView_FitToView)
        self.menuView.addAction(self.actionView_100Zoom)
        self.menuView.addSeparator()
        self.menuView.addAction(self.actionView_Fullscreen_F11)
        self.menuView.addAction(self.actionView_TheatreMode)
        self.menuView.addSeparator()
        self.menuView.addAction(self.actionView_FaceCompare)
        self.menuView.addAction(self.actionView_FaceLikeness)
        self.menuView.addSeparator()
        for option in self._get_mask_show_options():
            self.menuView.addAction(self._view_mask_actions[option])

        self.addAction(self.actionView_FitToView)
        self.addAction(self.actionView_100Zoom)
        self.addAction(self.actionView_TheatreMode)
        self.menuView.aboutToShow.connect(self._sync_viewer_menu_actions)
        self._sync_viewer_menu_actions()
        self._view_navigation_actions_installed = True

    def _install_compare_mask_toggle_buttons(self):
        """Initialize hidden compare/mask checkbox state without visible media-bar buttons."""
        if getattr(self, "_compare_mask_toggle_buttons_installed", False):
            return
        compare_checkbox = getattr(self, "faceCompareCheckBox", None)
        if compare_checkbox is not None:
            self.view_face_compare_enabled = compare_checkbox.isChecked()
            compare_checkbox.hide()

        mask_checkbox = getattr(self, "faceMaskCheckBox", None)
        if mask_checkbox is not None:
            self.view_face_mask_enabled = mask_checkbox.isChecked()
            mask_checkbox.hide()

        self._compare_mask_toggle_buttons_installed = True

    def _install_face_likeness_controls(self) -> None:
        """Install the opt-in Face Likeness Meter toggle/badge in the preview toolbar."""
        if hasattr(self, "faceLikenessButton"):
            return

        layout = getattr(self, "mediaControlsMainLayout", None)
        parent = getattr(self, "mediaControlsCenterWidget", None)
        if layout is None or parent is None:
            return

        scan_button = getattr(self, "scanToolsToggleButton", None)
        insertion_index = layout.indexOf(scan_button) if scan_button is not None else -1
        if insertion_index < 0:
            insertion_index = layout.count()

        sep_container = QtWidgets.QWidget(parent)
        sep_layout = QtWidgets.QHBoxLayout(sep_container)
        sep_layout.setContentsMargins(6, 0, 6, 0)
        sep_layout.setSpacing(0)
        sep_line = QtWidgets.QFrame(sep_container)
        sep_line.setFrameShape(QtWidgets.QFrame.Shape.VLine)
        sep_line.setFrameShadow(QtWidgets.QFrame.Shadow.Plain)
        sep_line.setFixedHeight(18)
        sep_line.setStyleSheet("color: rgba(180, 180, 180, 110);")
        sep_layout.addWidget(sep_line)
        self.faceLikenessControlsSeparator = sep_container
        layout.insertWidget(insertion_index, sep_container)
        insertion_index += 1

        btn = QtWidgets.QToolButton(parent)
        btn.setObjectName("faceLikenessButton")
        btn.setCheckable(True)
        btn.setChecked(bool(getattr(self, "view_face_likeness_enabled", False)))
        btn.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextOnly)
        btn.setAutoRaise(True)
        btn.setMinimumWidth(104)
        btn.toggled.connect(self._set_face_likeness_enabled)
        self.faceLikenessButton = btn
        layout.insertWidget(insertion_index, btn)

        self.refresh_face_likeness_display()
        self._sync_media_controls_balance()

    def _apply_face_likeness_button_style(self, active: bool, tier: str) -> None:
        btn = getattr(self, "faceLikenessButton", None)
        if btn is None:
            return
        if not active:
            btn.setStyleSheet("")
            return

        tier_colors = {
            "low": ("#e05252", "rgba(224, 82, 82, 0.22)"),
            "medium": ("#e0a23b", "rgba(224, 162, 59, 0.22)"),
            "good": ("#4caf7a", "rgba(76, 175, 122, 0.22)"),
            "high": ("#2ecc71", "rgba(46, 204, 113, 0.26)"),
            "neutral": ("rgba(140, 150, 165, 0.65)", "rgba(140, 150, 165, 0.16)"),
        }
        border_color, bg_color = tier_colors.get(tier, tier_colors["neutral"])
        btn.setStyleSheet(
            "QToolButton#faceLikenessButton {"
            f" border: 1px solid {border_color};"
            f" background-color: {bg_color};"
            " border-radius: 5px;"
            " padding: 2px 8px;"
            " font-weight: 600;"
            "}"
        )

    def _set_face_likeness_enabled(self, checked: bool) -> None:
        """Toggle single-frame Face Likeness evaluation on or off."""
        enabled = bool(checked)
        self.view_face_likeness_enabled = enabled

        btn = getattr(self, "faceLikenessButton", None)
        if btn is not None and btn.isChecked() != enabled:
            btn.blockSignals(True)
            btn.setChecked(enabled)
            btn.blockSignals(False)

        self._sync_runtime_toggle_mirrors()
        self._sync_viewer_menu_actions()

        if not enabled:
            self._last_face_likeness_result = None
            self._face_likeness_playback_paused = False
            from app.processors.face_likeness import unload_all_adaface_models

            unload_all_adaface_models(getattr(self, "models_processor", None))
            self.refresh_face_likeness_display()
            return

        vp = getattr(self, "video_processor", None)
        is_playing = bool(
            vp is not None
            and (
                getattr(vp, "processing", False)
                or getattr(vp, "recording", False)
                or getattr(vp, "is_processing_segments", False)
            )
        )
        self._face_likeness_playback_paused = is_playing
        self._last_face_likeness_result = None
        if is_playing:
            self.refresh_face_likeness_display()
            return

        has_loaded_media = bool(
            vp is not None
            and getattr(vp, "file_type", None) in ("image", "video")
            and getattr(vp, "media_path", None)
        )
        if not has_loaded_media:
            self.refresh_face_likeness_display()
            return

        if btn is not None:
            btn.setText("Likeness: …")
            btn.setToolTip("Evaluating Face Likeness on the current preview frame...")
            self._apply_face_likeness_button_style(True, "neutral")
        common_widget_actions.refresh_frame(self)

    @QtCore.Slot(int, object)
    def _on_face_likeness_updated(self, generation: int, result: object) -> None:
        """Receive single-frame Face Likeness evaluation results on the GUI thread."""
        if not bool(getattr(self, "view_face_likeness_enabled", False)):
            return
        vp = getattr(self, "video_processor", None)
        wpm = getattr(vp, "worker_pool_manager", None) if vp is not None else None
        active_gen = (
            getattr(wpm, "active_single_frame_request_generation", 0)
            if wpm is not None
            else 0
        )
        if generation != 0 and active_gen != 0 and generation != active_gen:
            return
        self._face_likeness_playback_paused = False
        self._last_face_likeness_result = result
        self.refresh_face_likeness_display()
        common_widget_actions.update_gpu_memory_progressbar(self)

    def set_face_likeness_playback_paused(self, paused: bool) -> None:
        """Reflect whether Face Likeness evaluation is paused during playback/recording."""
        self._face_likeness_playback_paused = bool(paused)
        self.refresh_face_likeness_display()

    def _on_face_likeness_processing_stopped(self) -> None:
        self.set_face_likeness_playback_paused(False)

    def refresh_face_likeness_display(self) -> None:
        """Render the Face Likeness pill text, color tier, and hover tooltip from cached state."""
        btn = getattr(self, "faceLikenessButton", None)
        if btn is None:
            return

        enabled = bool(getattr(self, "view_face_likeness_enabled", False))
        if not enabled:
            model_sel = self.control.get(
                "FaceLikenessModelSelection", "AdaFace ViT-Base (WebFace12M)"
            )
            btn.setText("Likeness")
            btn.setToolTip(
                "Face Likeness Meter (OFF)\n"
                "Click to measure swapped-face similarity against your assigned source "
                "photos on paused preview frames.\n"
                f"Selected model: {model_sel}\n"
                "Runs only on single-frame preview (paused during playback/recording) "
                "and automatically unloads the evaluator model after each check."
            )
            self._apply_face_likeness_button_style(False, "neutral")
            return

        if getattr(self, "_face_likeness_playback_paused", False):
            btn.setText("Likeness: ⏸")
            btn.setToolTip(
                "Face Likeness Meter paused during playback/recording.\n"
                "Pause playback or scrub to a frame to evaluate likeness."
            )
            self._apply_face_likeness_button_style(True, "neutral")
            return

        result = getattr(self, "_last_face_likeness_result", None)
        if result is None:
            model_sel = self.control.get(
                "FaceLikenessModelSelection", "AdaFace ViT-Base (WebFace12M)"
            )
            btn.setText("Likeness: —")
            btn.setToolTip(
                "Face Likeness Meter (ON)\n"
                f"Evaluator: {model_sel}\n"
                "Enable Swap Faces with an assigned source face on a paused preview "
                "frame to compute likeness."
            )
            self._apply_face_likeness_button_style(True, "neutral")
            return

        selected_fid = getattr(self, "selected_target_face_id", None)
        selected_fid_str = str(selected_fid) if selected_fid is not None else None
        btn.setText(result.format_badge_text(selected_fid_str))
        btn.setToolTip(result.format_tooltip_text(selected_fid_str))
        self._apply_face_likeness_button_style(
            True, result.format_badge_tier(selected_fid_str)
        )

    def _set_panel_visibility(self, panel_key: str, checked: bool):
        """Apply panel visibility from the visible View menu actions."""
        self.panel_visibility_state[panel_key] = checked

        panel_handlers = {
            "target_media": layout_actions.show_hide_input_target_media_panel,
            "input_faces": layout_actions.show_hide_input_faces_panel,
            "jobs": layout_actions.show_hide_input_jobs_panel,
            "faces": layout_actions.show_hide_faces_panel,
            "parameters": layout_actions.show_hide_parameters_panel,
        }
        panel_handlers[panel_key](self, checked)
        if panel_key == "faces":
            self._on_faces_panel_toggled(checked)

        action = getattr(self, f"actionViewToggle_{panel_key}", None)
        if action is not None and action.isChecked() != checked:
            action.blockSignals(True)
            action.setChecked(checked)
            action.blockSignals(False)

    def _constrain_job_manager_min_width(self):
        """Prevent Job Manager content from forcing a large left-dock min width."""
        dock = getattr(self, "jobManagerDockWidget", None)
        if dock is None:
            return
        dock.setMinimumWidth(80)
        contents = dock.widget()
        if contents is not None:
            contents.setMinimumWidth(80)
            contents.setSizePolicy(
                QtWidgets.QSizePolicy.Policy.Preferred,
                QtWidgets.QSizePolicy.Policy.Preferred,
            )
        for btn_name in (
            "addJobButton",
            "loadJobButton",
            "deleteJobButton",
            "refreshJobListButton",
            "buttonProcessAll",
            "buttonProcessSelected",
        ):
            btn = getattr(self, btn_name, None)
            if btn is None:
                continue
            btn.setMinimumWidth(0)
            sp = btn.sizePolicy()
            sp.setHorizontalPolicy(QtWidgets.QSizePolicy.Policy.Minimum)
            btn.setSizePolicy(sp)
        job_list = getattr(self, "jobQueueList", None)
        if job_list is not None:
            job_list.setMinimumWidth(0)

    def _panel_widget_for_key(self, panel_key: str):
        panel_widgets = {
            "target_media": self.input_Target_DockWidget,
            "input_faces": self.input_Faces_DockWidget,
            "jobs": self.jobManagerDockWidget,
            "faces": self.facesPanelGroupBox,
            "parameters": self.controlOptionsDockWidget,
        }
        return panel_widgets[panel_key]

    def _current_panel_visibility(self, panel_key: str) -> bool:
        return not self._panel_widget_for_key(panel_key).isHidden()

    def _sync_panel_visibility_action(self, panel_key: str, checked: bool):
        self.panel_visibility_state[panel_key] = checked
        action = getattr(self, f"actionViewToggle_{panel_key}", None)
        if action is not None and action.isChecked() != checked:
            action.blockSignals(True)
            action.setChecked(checked)
            action.blockSignals(False)

    def _refresh_panel_visibility_state_from_widgets(self):
        for panel_key in self.panel_visibility_state:
            self._sync_panel_visibility_action(
                panel_key, self._current_panel_visibility(panel_key)
            )

    def _install_panel_visibility_sync(self):
        if getattr(self, "_panel_visibility_sync_installed", False):
            return

        dock_sync_specs = [
            ("target_media", self.input_Target_DockWidget),
            ("input_faces", self.input_Faces_DockWidget),
            ("jobs", self.jobManagerDockWidget),
            ("parameters", self.controlOptionsDockWidget),
        ]
        for panel_key, dock_widget in dock_sync_specs:
            dock_widget.visibilityChanged.connect(
                lambda visible, key=panel_key: self._sync_panel_visibility_action(
                    key, visible
                )
            )

        self._panel_visibility_sync_installed = True

    def _sync_runtime_toggle_mirrors(self) -> None:
        """Push plain-bool UI toggle mirrors into video_processor.feeder_control under state_lock."""
        vp = getattr(self, "video_processor", None)
        if vp is None:
            return
        lock = getattr(vp, "state_lock", None)
        fc = getattr(vp, "feeder_control", None)
        if not isinstance(fc, dict):
            return
        updates = {
            "swap_enabled": bool(getattr(self, "swap_faces_enabled", False)),
            "edit_enabled": bool(getattr(self, "edit_faces_enabled", False)),
            "is_view_face_compare": bool(
                getattr(self, "view_face_compare_enabled", False)
            ),
            "is_view_face_mask": bool(getattr(self, "view_face_mask_enabled", False)),
            "is_face_likeness_enabled": bool(
                getattr(self, "view_face_likeness_enabled", False)
            ),
        }
        if lock is not None:
            with lock:
                fc.update(updates)
        else:
            fc.update(updates)

    def _on_swap_faces_toggled(self, checked: bool) -> None:
        self.swap_faces_enabled = bool(checked)
        self._sync_runtime_toggle_mirrors()

    def _on_edit_faces_toggled(self, checked: bool) -> None:
        self.edit_faces_enabled = bool(checked)
        self._sync_runtime_toggle_mirrors()

    def _on_compare_checkbox_toggled(self, checked: bool) -> None:
        self.view_face_compare_enabled = bool(checked)
        self._sync_runtime_toggle_mirrors()

    def _on_mask_checkbox_toggled(self, checked: bool) -> None:
        self.view_face_mask_enabled = bool(checked)
        self._sync_runtime_toggle_mirrors()

    def _set_compare_mode(self, mode_key: str, checked: bool):
        """Apply compare/mask preview mode from shared hidden checkbox state."""
        if mode_key == "compare":
            self.view_face_compare_enabled = checked
            checkbox = getattr(self, "faceCompareCheckBox", None)
        else:
            self.view_face_mask_enabled = checked
            checkbox = getattr(self, "faceMaskCheckBox", None)

        if checkbox is not None and checkbox.isChecked() != checked:
            checkbox.blockSignals(True)
            checkbox.setChecked(checked)
            checkbox.blockSignals(False)
        self._sync_runtime_toggle_mirrors()
        video_control_actions.process_compare_checkboxes(self)
        self._sync_viewer_menu_actions()

    def _get_mask_show_selection_widget(self):
        return self.parameter_widgets.get("MaskShowSelection")

    def _get_mask_show_label_map(self) -> dict[str, str]:
        return {
            "swap_mask": "Swap",
            "diff": "Differencing",
            "texture": "Texture Transfer",
        }

    def _get_mask_show_options(self) -> list[str]:
        widget = self._get_mask_show_selection_widget()
        if isinstance(widget, widget_components.SelectionBox):
            values = []
            for index in range(widget.count()):
                item_value = widget.itemData(index)
                values.append(
                    item_value if item_value is not None else widget.itemText(index)
                )
            return values
        return list(MASK_SHOW_OPTIONS)

    def _get_current_mask_show_value(self) -> str:
        widget = self._get_mask_show_selection_widget()
        if isinstance(widget, widget_components.SelectionBox):
            current_value = widget.currentData()
            if current_value:
                return str(current_value)
            current_value = widget.currentText()
            if current_value:
                return current_value
        return str(
            self.current_widget_parameters.get(
                "MaskShowSelection",
                MASK_SHOW_DEFAULT,
            )
        )

    def _mask_show_option_label(self, value: str) -> str:
        return self._get_mask_show_label_map().get(
            value, value.replace("_", " ").title()
        )

    def _mask_show_context_menu_label(self, value: str) -> str:
        context_labels = {
            "swap_mask": "Swap Mask",
            "diff": "Differencing Mask",
            "texture": "Texture Transfer Mask",
        }
        return context_labels.get(value, self._mask_show_option_label(value))

    def _is_fullscreen_menu_active(self) -> bool:
        return self.isFullScreen()

    def _handle_viewer_mask_action(self, value: str, checked: bool):
        current_value = self._get_current_mask_show_value()
        if self.view_face_mask_enabled and value == current_value and not checked:
            self._set_compare_mode("mask", False)
        elif checked or not self.view_face_mask_enabled or value != current_value:
            self._select_mask_show_option(value)
        self._sync_viewer_menu_actions()

    def _select_mask_show_option(self, value: str):
        widget = self._get_mask_show_selection_widget()
        if isinstance(widget, widget_components.SelectionBox):
            current_value = widget.currentData()
            if current_value != value:
                widget.set_value(value)
        else:
            common_widget_actions.update_parameter(self, "MaskShowSelection", value)
        if not self.view_face_mask_enabled:
            self._set_compare_mode("mask", True)
        else:
            self._sync_viewer_menu_actions()

    def _connect_mask_show_selection_sync(self):
        if getattr(self, "_mask_show_selection_sync_installed", False):
            return
        widget = self._get_mask_show_selection_widget()
        if isinstance(widget, widget_components.SelectionBox):
            current_value = self._get_current_mask_show_value()
            label_map = self._get_mask_show_label_map()
            widget.blockSignals(True)
            widget.clear()
            for option in MASK_SHOW_OPTIONS:
                widget.addItem(label_map.get(option, option), option)
            widget.set_value(current_value)
            widget.blockSignals(False)
            self._mask_show_selection_sync_installed = True

    def _setup_iris_color_widget_decorations(self):
        """Attach color swatch icons, hue gradient styling, and input iris preview strip."""
        try:
            from app.processors import iris_color

            widgets = getattr(self, "parameter_widgets", None) or {}
            combo = widgets.get("IrisColorSelection")
            hue = widgets.get("IrisColorHueSlider")
            sat = widgets.get("IrisColorSaturationSlider")
            enable_toggle = widgets.get("IrisColorEnableToggle")
            if combo is None or hue is None or sat is None:
                return
            if not all(k in widgets for k in iris_color.CHANNELS):
                return

            combo.setIconSize(QtCore.QSize(22, 14))

            def _set_swatch(
                name: str, color: tuple[float, float, float] | None
            ) -> None:
                row = combo.findText(name)
                if row < 0:
                    return
                if color is None:
                    combo.setItemIcon(row, QtGui.QIcon())
                    return
                tile = QtGui.QPixmap(22, 14)
                tile.fill(
                    QtGui.QColor(
                        *(round(max(0.0, min(255.0, float(v)))) for v in color)
                    )
                )
                combo.setItemIcon(row, QtGui.QIcon(tile))

            for preset_name, preset_rgb in iris_color.PALETTE.items():
                _set_swatch(preset_name, preset_rgb)

            hue.setStyleSheet(
                "ParameterSlider::groove:horizontal { height: 7px; border-radius: 3px;"
                "background: qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #ef5350,stop:0.167 #ffdb33,"
                "stop:0.333 #57ea4e,stop:0.5 #3ee1e7,stop:0.667 #3d55ff,stop:0.833 #e43ee4,stop:1 #ef5350); }"
                "ParameterSlider::sub-page:horizontal,ParameterSlider::add-page:horizontal {background:transparent;}"
            )

            def _redraw_custom_swatches(*_args) -> None:
                data = {
                    k: widgets[k].value()
                    for k in (
                        *iris_color.CHANNELS,
                        "IrisColorHueSlider",
                        "IrisColorSaturationSlider",
                    )
                }
                for mode in (iris_color.HUE, iris_color.RGB):
                    data["IrisColorSelection"] = mode
                    _set_swatch(mode, iris_color.selected_color(data))

            for slider_widget in (hue, sat, *(widgets[k] for k in iris_color.CHANNELS)):
                slider_widget.valueChanged.connect(_redraw_custom_swatches)
            combo.currentIndexChanged.connect(_redraw_custom_swatches)
            _redraw_custom_swatches()

            # Insert compact Input Iris preview strip directly below IrisColorSelection
            # using combo.below_row_widget so show/hide follows IrisColorEnableToggle natively.
            self._iris_set_swatch_fn = _set_swatch
            self._iris_preview_gen = 0
            self._iris_preview_widget = None
            self._iris_preview_dirty = False
            self._iris_preview_worker_lock = threading.Lock()
            self._iris_preview_pending: tuple[int, object, bool, object] | None = None
            self._iris_preview_worker_active = False
            row_widget = getattr(combo, "row_widget", None)
            parent_container = (
                row_widget.parentWidget() if row_widget is not None else None
            )
            form_layout = (
                parent_container.layout() if parent_container is not None else None
            )
            if isinstance(form_layout, QtWidgets.QFormLayout):
                preview_widget = _IrisSourcePreviewWidget(parent_container)
                row_idx, _role = form_layout.getWidgetPosition(row_widget)
                if row_idx >= 0:
                    form_layout.insertRow(row_idx + 1, preview_widget)
                else:
                    form_layout.addRow(preview_widget)
                combo.below_row_widget = preview_widget
                preview_widget.setVisible(bool(row_widget.isVisible()))
                preview_widget.profile_ready.connect(self._on_iris_preview_ready)
                preview_widget.resample_button.clicked.connect(
                    lambda: self.refresh_iris_source_preview(force_resample=True)
                )
                self._iris_preview_widget = preview_widget

            if enable_toggle is not None:
                enable_toggle.toggled.connect(
                    lambda *_args: self.refresh_iris_source_preview()
                )
            combo.currentIndexChanged.connect(
                lambda *_args: self.refresh_iris_source_preview()
            )
            self.refresh_iris_source_preview()
        except Exception as exc:  # noqa: BLE001
            print(
                f"[WARN] Iris Color swatch decorations unavailable ({type(exc).__name__}): {exc}"
            )

    def _on_iris_preview_ready(
        self, gen: int, profile: object, force_resample: bool
    ) -> None:
        if gen != getattr(self, "_iris_preview_gen", 0):
            return
        preview = getattr(self, "_iris_preview_widget", None)
        if preview is None or not isValid(preview):
            return
        from app.processors import iris_color

        clean_prof = profile if isinstance(profile, dict) else None
        preview.set_profile(
            clean_prof,
            placeholder_hint="No open eyes detected in assigned sources",
        )
        set_swatch = getattr(self, "_iris_set_swatch_fn", None)
        if callable(set_swatch):
            set_swatch(
                iris_color.SOURCE,
                tuple(clean_prof["rgb"]) if clean_prof is not None else None,
            )

        if force_resample and clean_prof is not None:
            widgets = getattr(self, "parameter_widgets", None) or {}
            enable_toggle = widgets.get("IrisColorEnableToggle")
            combo = widgets.get("IrisColorSelection")
            if (
                enable_toggle is not None
                and enable_toggle.isChecked()
                and combo is not None
                and combo.currentText() == iris_color.SOURCE
            ):
                common_widget_actions.refresh_frame(self)

    def refresh_iris_source_preview(self, force_resample: bool = False) -> None:
        """Update the Layout Tab iris preview widget from cached or async-sampled input sources."""
        if not force_resample and (
            getattr(self, "_batch_update_in_progress", False)
            or getattr(self, "_syncing_marker_widgets", False)
        ):
            self._iris_preview_dirty = True
            return
        self._iris_preview_dirty = False

        preview = getattr(self, "_iris_preview_widget", None)
        if preview is None or not isValid(preview):
            return

        from app.processors import iris_color

        set_swatch = getattr(self, "_iris_set_swatch_fn", None)
        target = getattr(self, "cur_selected_target_face_button", None)
        if target is None or (
            isinstance(target, QtCore.QObject) and not isValid(target)
        ):
            self._iris_preview_gen = int(getattr(self, "_iris_preview_gen", 0)) + 1
            preview.set_profile(None, placeholder_hint="Select a target face")
            if callable(set_swatch):
                set_swatch(iris_color.SOURCE, None)
            return

        assigned_inputs = getattr(target, "assigned_input_faces", None) or {}
        assigned_embeds = getattr(target, "assigned_merged_embeddings", None) or {}
        if not assigned_inputs and not assigned_embeds:
            self._iris_preview_gen = int(getattr(self, "_iris_preview_gen", 0)) + 1
            preview.set_profile(
                None, placeholder_hint="Assign an input face or embedding"
            )
            if callable(set_swatch):
                set_swatch(iris_color.SOURCE, None)
            return

        cached_prof = None
        needs_async = True
        if not force_resample:
            cached_prof, needs_async = iris_color.peek_cached_target_iris_profile(
                self, target
            )
            if cached_prof is not None:
                preview.set_profile(cached_prof)
                if callable(set_swatch):
                    set_swatch(iris_color.SOURCE, tuple(cached_prof["rgb"]))
            elif not needs_async:
                hint = (
                    "No iris profile (right-click embedding to sample)"
                    if assigned_embeds and not assigned_inputs
                    else "No open eyes detected in assigned sources"
                )
                preview.set_profile(None, placeholder_hint=hint)
                if callable(set_swatch):
                    set_swatch(iris_color.SOURCE, None)

        widgets = getattr(self, "parameter_widgets", None) or {}
        enable_toggle = widgets.get("IrisColorEnableToggle")
        combo = widgets.get("IrisColorSelection")
        iris_enabled = bool(enable_toggle is not None and enable_toggle.isChecked())
        is_source_mode = bool(
            combo is not None and combo.currentText() == iris_color.SOURCE
        )
        iris_active = iris_enabled and is_source_mode
        should_analyze = bool(force_resample) or (needs_async and iris_active)
        if not should_analyze:
            if cached_prof is None and needs_async:
                hint = (
                    "Select 'Sample input face' or click ↻ to sample"
                    if iris_enabled
                    else "Enable Iris Color or click ↻ to sample"
                )
                preview.set_profile(None, placeholder_hint=hint)
            return

        if not force_resample:
            vp = getattr(self, "video_processor", None)
            is_recording = bool(getattr(vp, "recording", False))
            scan_active = bool(
                video_control_actions.is_issue_scan_active(self)
                if hasattr(video_control_actions, "is_issue_scan_active")
                else False
            )
            if is_recording or scan_active:
                if cached_prof is None:
                    preview.set_profile(
                        None, placeholder_hint="Sampling deferred while busy"
                    )
                return

        snapshot = iris_color.snapshot_target_sources(self, target)
        if snapshot is None:
            return
        fw = getattr(self, "function_worker", None)

        self._iris_preview_gen = int(getattr(self, "_iris_preview_gen", 0)) + 1
        req_gen = self._iris_preview_gen
        preview.set_loading("Analyzing input eyes...")

        worker_lock = getattr(self, "_iris_preview_worker_lock", None)
        if worker_lock is None:
            worker_lock = threading.Lock()
            self._iris_preview_worker_lock = worker_lock

        def _drain_worker() -> None:
            while True:
                with worker_lock:
                    job = getattr(self, "_iris_preview_pending", None)
                    self._iris_preview_pending = None
                    if job is None:
                        self._iris_preview_worker_active = False
                        return
                job_gen, job_snap, job_force, job_fw = job
                if job_gen != getattr(self, "_iris_preview_gen", 0):
                    continue
                prof = None
                try:
                    prof = iris_color.resolve_snapshot_iris_profile(
                        job_fw,
                        job_snap,
                        force=job_force,
                        include_thumbnail=True,
                    )
                except Exception:  # noqa: BLE001
                    prof = None
                try:
                    if isValid(preview):
                        preview.profile_ready.emit(job_gen, prof, job_force)
                except RuntimeError:
                    pass

        start_thread = False
        with worker_lock:
            self._iris_preview_pending = (req_gen, snapshot, force_resample, fw)
            if not getattr(self, "_iris_preview_worker_active", False):
                self._iris_preview_worker_active = True
                start_thread = True
        if start_thread:
            threading.Thread(
                target=_drain_worker, daemon=True, name="iris-preview"
            ).start()

    def _sync_viewer_menu_actions(self):
        fullscreen_action = getattr(self, "actionView_Fullscreen_F11", None)
        if fullscreen_action is not None:
            fullscreen_action.blockSignals(True)
            fullscreen_action.setCheckable(True)
            fullscreen_action.setChecked(self._is_fullscreen_menu_active())
            fullscreen_action.setEnabled(True)
            fullscreen_action.blockSignals(False)

        theatre_action = getattr(self, "actionView_TheatreMode", None)
        if theatre_action is not None:
            theatre_action.blockSignals(True)
            theatre_action.setCheckable(True)
            theatre_action.setChecked(bool(getattr(self, "is_theatre_mode", False)))
            theatre_action.blockSignals(False)

        compare_action = getattr(self, "actionView_FaceCompare", None)
        if compare_action is not None:
            compare_action.blockSignals(True)
            compare_action.setChecked(bool(self.view_face_compare_enabled))
            compare_action.setEnabled(
                bool(getattr(self, "viewer_mode_actions_enabled", True))
            )
            compare_action.blockSignals(False)

        likeness_action = getattr(self, "actionView_FaceLikeness", None)
        if likeness_action is not None:
            likeness_action.blockSignals(True)
            likeness_action.setChecked(
                bool(getattr(self, "view_face_likeness_enabled", False))
            )
            likeness_action.blockSignals(False)

        current_mask_value = self._get_current_mask_show_value()
        viewer_mode_actions_enabled = bool(
            getattr(self, "viewer_mode_actions_enabled", True)
        )
        for option, action in getattr(self, "_view_mask_actions", {}).items():
            action.blockSignals(True)
            action.setChecked(
                bool(self.view_face_mask_enabled) and option == current_mask_value
            )
            action.setEnabled(viewer_mode_actions_enabled)
            action.blockSignals(False)

    def _install_media_controls_separator(self):
        """Insert visual dividers between control groups in the media button row."""
        if getattr(self, "_media_controls_separator", None) is not None:
            return

        def _make_separator(
            name: str, height: int = 16, margin: int = 3
        ) -> QtWidgets.QWidget:
            separator_container = QtWidgets.QWidget(self.mediaLayout)
            separator_container.setObjectName(f"{name}Container")
            separator_layout = QtWidgets.QHBoxLayout(separator_container)
            separator_layout.setContentsMargins(margin, 0, margin, 0)
            separator_layout.setSpacing(0)
            separator = QtWidgets.QFrame(separator_container)
            separator.setObjectName(name)
            separator.setFrameShape(QtWidgets.QFrame.Shape.VLine)
            separator.setFrameShadow(QtWidgets.QFrame.Shadow.Plain)
            separator.setLineWidth(1)
            separator.setMidLineWidth(0)
            separator.setFixedHeight(height)
            separator.setStyleSheet("color: rgba(180, 180, 180, 110);")
            separator_layout.addWidget(separator)
            separator_container.setProperty("defaultMargin", margin)
            return separator_container

        transport_layout = getattr(self, "mediaControlsMainLayout", None)
        if transport_layout is not None:
            playback_marker_separator = _make_separator("mediaControlsSeparator")
            insert_index = transport_layout.indexOf(self.frameRewindButton)
            if insert_index != -1:
                transport_layout.insertWidget(insert_index, playback_marker_separator)
                self._media_controls_separator = playback_marker_separator
            marker_view_separator = _make_separator("mediaControlsViewSeparator")
            insert_index = transport_layout.indexOf(self.liveSoundButton)
            if insert_index != -1:
                transport_layout.insertWidget(insert_index, marker_view_separator)
                self._media_controls_view_separator = marker_view_separator

        self._sync_media_controls_balance()

    def _sync_media_controls_balance(self):
        """Update the spacing in the media and scan toolbar rows."""
        for viewport_name, row_name in (
            ("mediaControlsViewportWidget", "mediaControlsMainLayout"),
            ("scanControlsContainer", "scanControlsLayout"),
        ):
            viewport = getattr(self, viewport_name, None)
            row = getattr(self, row_name, None)
            if viewport is not None and row is not None:
                layout_actions.balance_centered_toolbar(viewport, row)

        for separator_name in (
            "_media_controls_separator",
            "_media_controls_view_separator",
            "screenshotControlsSeparator",
            "faceLikenessControlsSeparator",
        ):
            separator_container = getattr(self, separator_name, None)
            if separator_container is None or separator_container.layout() is None:
                continue
            separator_container.layout().setContentsMargins(3, 0, 3, 0)

    def _configure_faces_panel_button_column(self):
        """Keep the left-side face buttons matched to the visible target-faces box height."""
        buttons = [
            self.findTargetFacesButton,
            self.clearTargetFacesButton,
            self.swapfacesButton,
            self.editFacesButton,
        ]

        self.gridLayout_2.setRowStretch(1, 1)
        self.controlButtonsLayout.setSpacing(3)

        if getattr(self, "_faces_list_offset_container", None) is None:
            self._faces_list_offset_container = QtWidgets.QWidget(self)
            offset_layout = QtWidgets.QVBoxLayout(self._faces_list_offset_container)
            offset_layout.setContentsMargins(0, 30, 0, 0)  # push list down 30px
            offset_layout.setSpacing(0)
            self.gridLayout_2.removeWidget(self.targetFacesList)
            offset_layout.addWidget(self.targetFacesList)
            self.gridLayout_2.addWidget(self._faces_list_offset_container, 1, 1, 1, 1)

        batch_button = getattr(self, "batchImageButton", None)
        if batch_button is not None:
            row_width = batch_button.parentWidget().layout().sizeHint().width()
            self.targetFacesList.setMinimumWidth(max(_FACES_LIST_MIN_WIDTH, row_width))
        self.gridLayout_2.setColumnStretch(1, 1)
        self.gridLayout_2.setColumnStretch(2, 2)
        self.targetFacesList.setMinimumHeight(_FACES_PANEL_ROW_HEIGHT)
        self.targetFacesList.setMaximumHeight(_FACES_PANEL_ROW_HEIGHT)

        margins = self.controlButtonsLayout.contentsMargins()
        if not hasattr(self, "_faces_buttons_base_top_margin"):
            self._faces_buttons_base_top_margin = margins.top()
        _btns_top_offset = 30  # match faces list offset
        self.controlButtonsLayout.setContentsMargins(
            margins.left(),
            self._faces_buttons_base_top_margin + _btns_top_offset,
            margins.right(),
            margins.bottom(),
        )
        margins = self.controlButtonsLayout.contentsMargins()
        spacing_total = self.controlButtonsLayout.spacing() * (len(buttons) - 1)
        margins_total = margins.top() + margins.bottom()
        button_height = max(
            1, (_FACES_PANEL_ROW_HEIGHT - spacing_total - margins_total) // len(buttons)
        )

        for i, button in enumerate(buttons):
            button.setMinimumHeight(button_height)
            button.setMaximumHeight(button_height)
            size_policy = button.sizePolicy()
            size_policy.setVerticalPolicy(QtWidgets.QSizePolicy.Fixed)
            button.setSizePolicy(size_policy)
            self.controlButtonsLayout.setStretch(i, 1)

        self.facesButtonsWidget.setMinimumHeight(_FACES_PANEL_ROW_HEIGHT)
        self.facesButtonsWidget.setMaximumHeight(_FACES_PANEL_ROW_HEIGHT)
        faces_widget_policy = self.facesButtonsWidget.sizePolicy()
        faces_widget_policy.setVerticalPolicy(QtWidgets.QSizePolicy.Fixed)
        self.facesButtonsWidget.setSizePolicy(faces_widget_policy)

        self.verticalWidget.setMinimumHeight(_FACES_PANEL_ROW_HEIGHT)
        self.verticalWidget.setMaximumHeight(_FACES_PANEL_ROW_HEIGHT)
        vertical_widget_policy = self.verticalWidget.sizePolicy()
        vertical_widget_policy.setVerticalPolicy(QtWidgets.QSizePolicy.Fixed)
        self.verticalWidget.setSizePolicy(vertical_widget_policy)

        target_width = self.saveImageButton.sizeHint().width()
        self.facesButtonsWidget.setMinimumWidth(target_width)
        self.facesButtonsWidget.setMaximumWidth(target_width)
        self.verticalWidget.setMinimumWidth(target_width)
        self.verticalWidget.setMaximumWidth(target_width)

        for button in buttons:
            button.setMinimumWidth(target_width)
            button.setMaximumWidth(target_width)

        panel_policy = self.facesPanelGroupBox.sizePolicy()
        panel_policy.setVerticalPolicy(QtWidgets.QSizePolicy.Preferred)
        self.facesPanelGroupBox.setSizePolicy(panel_policy)
        self.facesPanelGroupBox.setMinimumHeight(0)

    # ------------------------------------------------------------------
    # Layout helpers (work with box AND grid layouts, nested or not)
    # ------------------------------------------------------------------
    def _locate_in_layout(self, layout, widget):
        """Return (layout, index) of the layout that directly holds `widget`."""
        for i in range(layout.count()):
            item = layout.itemAt(i)
            if item is None:
                continue
            if item.widget() is widget:
                return layout, i
            child = item.layout()
            if child is not None:
                found = self._locate_in_layout(child, widget)
                if found:
                    return found
        return None

    def _find_widget_layout(self, widget):
        """Climb the parent chain until a layout containing `widget` is found."""
        parent = widget.parentWidget()
        while parent is not None:
            layout = parent.layout()
            if layout is not None:
                found = self._locate_in_layout(layout, widget)
                if found:
                    return found
            parent = parent.parentWidget()
        return None

    @staticmethod
    def _set_expanding(widget, horizontal=False, vertical=False):
        policy = widget.sizePolicy()
        if horizontal:
            policy.setHorizontalPolicy(QtWidgets.QSizePolicy.Expanding)
        if vertical:
            policy.setVerticalPolicy(QtWidgets.QSizePolicy.Expanding)
        widget.setSizePolicy(policy)

    def _set_widget_stretch(self, widget, stretch=1, horizontal=True):
        """Give `widget` a stretch factor in the layout that holds it."""
        found = self._find_widget_layout(widget)
        if not found:
            return
        layout, index = found
        if isinstance(layout, QtWidgets.QGridLayout):
            row, col, _rs, _cs = layout.getItemPosition(index)
            if horizontal:
                layout.setColumnStretch(col, stretch)
            else:
                layout.setRowStretch(row, stretch)
        elif isinstance(layout, QtWidgets.QBoxLayout):
            is_h = layout.direction() in (
                QtWidgets.QBoxLayout.LeftToRight,
                QtWidgets.QBoxLayout.RightToLeft,
            )
            if is_h == horizontal:
                layout.setStretch(index, stretch)

    def _place_container_at(self, anchor, container):
        """Put `container` into the layout cell that `anchor` currently occupies."""
        found = self._find_widget_layout(anchor)
        if not found:
            return False
        layout, index = found
        if isinstance(layout, QtWidgets.QGridLayout):
            row, col, rs, cs = layout.getItemPosition(index)
            layout.addWidget(container, row, col, rs, cs)
        elif isinstance(layout, QtWidgets.QBoxLayout):
            layout.insertWidget(index, container)
        else:
            return False
        return True

    def _detach_from_layout(self, widget):
        found = self._find_widget_layout(widget)
        if found:
            found[0].removeWidget(widget)

    # ------------------------------------------------------------------
    # Bottom area: batch buttons (left) + embedding controls (right)
    # ------------------------------------------------------------------
    def _apply_custom_bottom_layout(self):
        """Save Image | batch button row | embedding tools (+ the '+' button).

        Each group goes back into the grid cell its first widget used to occupy,
        so the batch buttons sit over the detected-faces list and the embedding
        tools sit exactly over the embeddings list.
        """
        if getattr(self, "_custom_bottom_layout_applied", False):
            return

        self.targetFacesList.setMinimumWidth(_FACES_LIST_MIN_WIDTH)
        self.inputEmbeddingsList.setMinimumWidth(_EMBEDDINGS_LIST_MIN_WIDTH)

        # Batch buttons share a row above the detected-faces list.
        batch_widget = QtWidgets.QWidget(self)
        batch_layout = QtWidgets.QHBoxLayout(batch_widget)
        batch_layout.setContentsMargins(0, 0, 0, 0)
        batch_layout.setSpacing(3)

        # Embedding tools occupy one row; search shares the tab header below.
        embed_widget = QtWidgets.QWidget(self)
        embed_layout = QtWidgets.QVBoxLayout(embed_widget)
        embed_layout.setContentsMargins(0, 0, 0, 0)
        embed_layout.setSpacing(3)
        embed_btn_row = QtWidgets.QHBoxLayout()
        embed_btn_row.setContentsMargins(0, 0, 0, 0)
        embed_btn_row.setSpacing(3)

        if not self._place_container_at(self.batchImageButton, batch_widget):
            batch_widget.deleteLater()
            embed_widget.deleteLater()
            return
        if not self._place_container_at(self.inputEmbeddingsSearchBox, embed_widget):
            embed_widget.deleteLater()
            return

        for w in (
            self.batchImageButton,
            self.batchallImageButton,
            self.inputEmbeddingsSearchBox,
            self.openEditorButton,
            self.openEmbeddingButton,
            self.saveEmbeddingButton,
            self.saveEmbeddingAsButton,
        ):
            self._detach_from_layout(w)

        batch_layout.addWidget(self.batchImageButton)
        batch_layout.addWidget(self.batchallImageButton)
        batch_layout.addStretch()
        for button in (self.batchImageButton, self.batchallImageButton):
            policy = button.sizePolicy()
            policy.setHorizontalPolicy(QtWidgets.QSizePolicy.Policy.Fixed)
            button.setSizePolicy(policy)

        self.inputEmbeddingsSearchBox.setMaximumWidth(_EMBEDDINGS_SEARCH_MAX_WIDTH)
        search = self.inputEmbeddingsSearchBox
        placeholder_width = QtGui.QFontMetrics(search.font()).horizontalAdvance(
            search.placeholderText()
        )
        search.setMinimumWidth(
            min(_EMBEDDINGS_SEARCH_MAX_WIDTH, placeholder_width + 20)
        )
        for btn in (
            self.openEditorButton,
            self.openEmbeddingButton,
            self.saveEmbeddingButton,
            self.saveEmbeddingAsButton,
        ):
            if not btn.text():
                btn.setFixedWidth(btn.iconSize().width() + 16)
            embed_btn_row.addWidget(btn)
        plus_button = self._find_embeddings_plus_button()
        if plus_button is not None:
            self._detach_from_layout(plus_button)
            embed_btn_row.addWidget(plus_button)
            plus_button.show()
        embed_btn_row.addStretch()
        embed_layout.addLayout(embed_btn_row)
        search_corner = QtWidgets.QWidget(self.embeddingTabs)
        search_layout = QtWidgets.QHBoxLayout(search_corner)
        search_layout.setContentsMargins(6, 0, 0, 0)
        search_layout.addWidget(search)
        self.embeddingTabs.setCornerWidget(
            search_corner, QtCore.Qt.Corner.TopRightCorner
        )
        search.show()

        # Save Image keeps its own cell, centered next to the batch buttons.
        save_loc = self._find_widget_layout(self.saveImageButton)
        if save_loc is not None:
            save_loc[0].setAlignment(
                self.saveImageButton,
                QtCore.Qt.AlignmentFlag.AlignLeft
                | QtCore.Qt.AlignmentFlag.AlignVCenter,
            )

        # Tighten spacing around the groups.
        for anchor in (batch_widget, embed_widget):
            loc = self._find_widget_layout(anchor)
            if loc is not None:
                loc[0].setSpacing(4)
        self.gridLayout_2.setVerticalSpacing(2)

        self._custom_bottom_layout_applied = True

    def _give_all_stretch_to(self, widget):
        """In the layout holding `widget`, only that column/item takes extra width."""
        found = self._find_widget_layout(widget)
        if not found:
            return
        layout, index = found
        if isinstance(layout, QtWidgets.QGridLayout):
            _row, col, _rs, _cs = layout.getItemPosition(index)
            for c in range(layout.columnCount()):
                layout.setColumnStretch(c, 1 if c == col else 0)
        elif isinstance(layout, QtWidgets.QBoxLayout) and layout.direction() in (
            QtWidgets.QBoxLayout.LeftToRight,
            QtWidgets.QBoxLayout.RightToLeft,
        ):
            for j in range(layout.count()):
                layout.setStretch(j, 1 if j == index else 0)

    def _find_embeddings_plus_button(self):
        """The '+' that adds a new embeddings tab (corner widget or plain button)."""
        tab = self.inputEmbeddingsList.parentWidget()
        while tab is not None and not isinstance(tab, QtWidgets.QTabWidget):
            tab = tab.parentWidget()
        if tab is not None:
            for corner in (
                QtCore.Qt.Corner.TopRightCorner,
                QtCore.Qt.Corner.TopLeftCorner,
            ):
                w = tab.cornerWidget(corner)
                if w is not None:
                    tab.setCornerWidget(None, corner)
                    return w
        media = getattr(self, "mediaControlsCenterWidget", None)
        for root in (self.facesPanelGroupBox, self):
            for b in root.findChildren(QtWidgets.QAbstractButton):
                if (b.text() or "").strip() == "+" and not (
                    media is not None and media.isAncestorOf(b)
                ):
                    return b
        return None

    def _install_dynamic_sizing(self):
        """Make the preview and the embeddings list follow the window size."""
        # Preview: expands in both directions and soaks up extra window height.
        self._set_expanding(self.graphicsViewFrame, horizontal=True, vertical=True)
        self._set_widget_stretch(self.graphicsViewFrame, 1, horizontal=False)
        self._set_widget_stretch(self.graphicsViewFrame, 1, horizontal=True)

        # Keep the faces column at its content width; embeddings take extra space.
        widget = self.inputEmbeddingsList
        while widget is not None and widget is not self.facesPanelGroupBox:
            self._set_expanding(widget, horizontal=True)
            self._give_all_stretch_to(widget)
            widget = widget.parentWidget()

    def _ensure_right_faces_strip(self):
        """Initializes the right faces strip container once."""
        if getattr(self, "_rightFacesStrip", None) is not None:
            return

        self._rightFacesStrip = QtWidgets.QWidget(self.dockWidgetContents_2)
        stripLayout = QtWidgets.QVBoxLayout(self._rightFacesStrip)
        stripLayout.setContentsMargins(0, 0, 0, 0)
        stripLayout.setSpacing(6)

        self._rightFacesFacesHolder = QtWidgets.QVBoxLayout()
        self._rightFacesFacesHolder.setContentsMargins(0, 0, 0, 0)
        self._rightFacesFacesHolder.setSpacing(0)
        stripLayout.addLayout(self._rightFacesFacesHolder)

        self._rightFacesButtonsRowContainer = QtWidgets.QWidget(self._rightFacesStrip)
        self._rightFacesButtonsRow = QtWidgets.QHBoxLayout(
            self._rightFacesButtonsRowContainer
        )
        self._rightFacesButtonsRow.setContentsMargins(0, 0, 0, 0)
        self._rightFacesButtonsRow.setSpacing(8)

        # Add a permanent stretch to push buttons to the left safely without memory leaks
        self._rightFacesButtonsRow.addStretch(1)

        stripLayout.addWidget(self._rightFacesButtonsRowContainer)
        self.gridLayout_5.addWidget(self._rightFacesStrip, 2, 0, 1, 1)

        sp_strip = self._rightFacesStrip.sizePolicy()
        sp_strip.setVerticalPolicy(QtWidgets.QSizePolicy.Fixed)
        self._rightFacesStrip.setSizePolicy(sp_strip)

        self.targetFacesList.setMaximumHeight(_FACE_STRIP_LIST_HEIGHT)
        self._rightFacesButtonsRowContainer.setFixedHeight(_FACE_STRIP_BUTTONS_HEIGHT)
        self._rightFacesStrip.setMaximumHeight(_FACE_STRIP_MAX_HEIGHT)

        self.gridLayout_5.setRowStretch(1, 1)
        self.gridLayout_5.setRowStretch(2, 0)

    def _move_faces_strip_to_right(self):
        """
        Moves widgets to the right strip.
        Adding a widget to a new layout automatically removes it from the old one in Qt.
        """
        self._rightFacesFacesHolder.addWidget(self.targetFacesList)
        self.targetFacesList.setMinimumWidth(_FACES_LIST_MIN_WIDTH)
        self.targetFacesList.setMaximumWidth(16777215)

        sp = self.targetFacesList.sizePolicy()
        sp.setVerticalStretch(1)
        self.targetFacesList.setSizePolicy(sp)

        btns = [
            (self.findTargetFacesButton, "Find"),
            (self.clearTargetFacesButton, "Clear"),
            (self.swapfacesButton, "Swap"),
            (self.editFacesButton, "Edit"),
        ]

        if not self._faceButtonsOriginalTexts:
            self._faceButtonsOriginalTexts = {
                btn.objectName(): btn.text() for btn, _ in btns
            }

        for i, (btn, short_text) in enumerate(btns):
            # Insert before the stretch item (which is at the end)
            self._rightFacesButtonsRow.insertWidget(i, btn)
            btn.setText(short_text)
            btn.setFlat(True)

        self.targetFacesList.setViewMode(QtWidgets.QListView.IconMode)
        self.targetFacesList.setWrapping(True)
        self.targetFacesList.setSpacing(4)
        self.targetFacesList.setMinimumHeight(60)
        self.targetFacesList.setMaximumHeight(_FACE_STRIP_LIST_HEIGHT)
        if getattr(self, "_rightFacesButtonsRowContainer", None) is not None:
            self._rightFacesButtonsRowContainer.setFixedHeight(
                _FACE_STRIP_BUTTONS_HEIGHT
            )
        if getattr(self, "_rightFacesStrip", None) is not None:
            self._rightFacesStrip.setMaximumHeight(_FACE_STRIP_MAX_HEIGHT)
            self._rightFacesStrip.show()

    def _restore_faces_strip_to_panel(self):
        """Restores widgets to their original left panel seamlessly."""
        if getattr(self, "_faces_list_offset_container", None) is not None:
            self._faces_list_offset_container.layout().addWidget(self.targetFacesList)
            self.gridLayout_2.addWidget(self._faces_list_offset_container, 1, 1, 1, 1)
        else:
            self.gridLayout_2.addWidget(self.targetFacesList, 1, 1, 1, 1)

        btns = [
            self.findTargetFacesButton,
            self.clearTargetFacesButton,
            self.swapfacesButton,
            self.editFacesButton,
        ]

        for btn in btns:
            self.controlButtonsLayout.addWidget(btn)
            orig = getattr(self, "_faceButtonsOriginalTexts", {}).get(btn.objectName())
            if orig:
                btn.setText(orig)
            btn.setFlat(True)

        strip = getattr(self, "_rightFacesStrip", None)
        if strip is not None:
            strip.setMaximumHeight(16777215)
            strip.hide()
        buttons_row = getattr(self, "_rightFacesButtonsRowContainer", None)
        if buttons_row is not None:
            buttons_row.setMinimumHeight(0)
            buttons_row.setMaximumHeight(16777215)

        # VERY IMPORTANT: Restore the icon mode so target face cards render properly
        self.targetFacesList.setViewMode(QtWidgets.QListView.IconMode)
        QtCore.QTimer.singleShot(0, self._configure_faces_panel_button_column)

    def open_embedding_editor(self):
        if self.embedding_editor_window is None:
            self.embedding_editor_window = EmbeddingGUI()
        self.embedding_editor_window.show()
