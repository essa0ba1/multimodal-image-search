import asyncio
import logging
import os
from pathlib import Path

import flet as ft

import qdrant
from client import EmbeddingClient
from indexer import ASSETS_DIR, Indexer, original_asset
from state import AppState, ImageItem, Status


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

FASTAPI_URL = os.getenv("EMBEDDING_URL", "http://127.0.0.1:8000/")
state = AppState()
client = EmbeddingClient(FASTAPI_URL)
indexer = Indexer(client, qdrant, state)


# ---------- Add tab ----------
def AddTab(page: ft.Page):
    progress = ft.ProgressBar(value=0, visible=False)
    label = ft.Text("")
    cancel = ft.TextButton("Cancel", visible=False, on_click=lambda e: indexer.cancel())
    picker = ft.FilePicker()
    page.services.append(picker)

    def upload_zone(icon, title, subtitle, on_click):
        return ft.Container(
            height=118,
            width=float("inf"),
            border=ft.Border.all(1, "#303030"),
            border_radius=14,
            alignment=ft.Alignment.CENTER,
            ink=True,
            on_click=on_click,
            content=ft.Column(
                controls=[
                    ft.Icon(
                        icon,
                        size=25,
                        color="#CCCCCC",
                    ),
                    ft.Text(
                        title,
                        size=16,
                        weight=ft.FontWeight.W_600,
                        color="#EEEEEE",
                    ),
                    ft.Text(
                        subtitle,
                        size=12,
                        color="#AAAAAA",
                    ),
                ],
                spacing=5,
                alignment=ft.MainAxisAlignment.CENTER,
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            ),
        )
    def refresh():
        c = state.counts()
        total = len(state.items)
        finished = c[Status.DONE] + c[Status.FAILED]
        busy = c[Status.PENDING] + c[Status.RUNNING] > 0
        progress.visible = cancel.visible = busy
        progress.value = finished / total if total else 0
        if busy:
            label.value = f"Indexing {finished}/{total}"
        elif indexer.error:
            label.value = indexer.error
        else:
            label.value = ""
        page.update()

    state.listeners.append(refresh)

    async def pick_images(e):
        files = await picker.pick_files(
            allow_multiple=True, file_type=ft.FilePickerFileType.IMAGE
        )
        if files:
            indexer.enqueue([ImageItem(name=f.name, path=f.path) for f in files])

    async def pick_url_list(e):
        files = await picker.pick_files(allow_multiple=False, allowed_extensions=["txt"])
        if not files:
            return
        with open(files[0].path, encoding="utf-8") as fh:
            urls = [l.strip() for l in fh if l.strip().startswith(("http://", "https://"))]
        indexer.enqueue([ImageItem(name=u.rsplit("/", 1)[-1] or "image", url=u) for u in urls])

    return ft.Column(
        expand=True,
        alignment=ft.MainAxisAlignment.CENTER,
        horizontal_alignment=ft.CrossAxisAlignment.CENTER,
        spacing=10,
        controls=[
            upload_zone(ft.Icons.ADD_A_PHOTO, "Tap to browse", "PNG, JPG, JPEG, WEBP", pick_images),
            upload_zone(ft.Icons.DESCRIPTION_OUTLINED, "Upload a URL list",
                        "TXT, one image URL per line", pick_url_list),
            progress, ft.Row([label, cancel], alignment=ft.MainAxisAlignment.CENTER),
        ],
    )


# ---------- Library tab ----------
def status_badge(item: ImageItem):
    icon, color = {
        Status.PENDING: (ft.Icons.SCHEDULE, ft.Colors.OUTLINE),
        Status.RUNNING: (ft.Icons.SYNC, ft.Colors.PRIMARY),
        Status.DONE:    (ft.Icons.CHECK_CIRCLE, ft.Colors.GREEN),
        Status.FAILED:  (ft.Icons.ERROR, ft.Colors.RED),
    }[item.status]
    return ft.Icon(icon, color=color, size=18)


def image_src(item: ImageItem) -> str | None:
    if item.sha:
        asset = original_asset(item.sha)
        if asset:
            return asset
    if item.path:
        return item.path
    if item.url and item.url.startswith(("http://", "https://")):
        return item.url
    return None


def LibraryTab(page: ft.Page):
    flt = {"v": "all"}
    grid = ft.GridView(expand=True, max_extent=140, spacing=8, run_spacing=8)
    summary = ft.Text("")

    def tile(item: ImageItem):
        src = image_src(item)
        picture = (
            ft.Image(src=src, fit=ft.BoxFit.COVER, expand=True)
            if src
            else ft.Container(
                expand=True,
                alignment=ft.Alignment.CENTER,
                bgcolor="#1E1E1E",
                content=ft.Text(
                    item.name,
                    size=11,
                    text_align=ft.TextAlign.CENTER,
                    max_lines=3,
                ),
            )
        )
        return ft.Stack(
            controls=[
                picture,
                ft.Container(status_badge(item), right=6, top=6),
            ],
            tooltip=item.error or item.name,
        )

    def refresh():
        c = state.counts()
        summary.value = f"{c[Status.DONE]} indexed · {c[Status.PENDING]+c[Status.RUNNING]} pending · {c[Status.FAILED]} failed"
        wanted = None if flt["v"] == "all" else Status(flt["v"])
        grid.controls = [tile(i) for i in state.items.values() if wanted is None or i.status == wanted]
        page.update()
        
    def on_filter(e):
        flt["v"] = list(e.control.selected)[0]
        refresh()

    state.listeners.append(refresh)

    return ft.Column(expand=True, controls=[
        ft.SegmentedButton(
            selected=["all"], on_change=on_filter,
            segments=[ft.Segment(value=v, label=ft.Text(t)) for v, t in
                      [("all", "All"), ("done", "Done"), ("pending", "Pending"), ("failed", "Failed")]],
        ),
        summary,
        ft.TextButton("Retry all failed", on_click=lambda e: indexer.retry_failed()),
        grid,
    ])


# ---------- Search tab ----------

def SearchTab(page: ft.Page):

    # =====================================================
    # State
    # =====================================================

    selected_image: bytes | None = None
    selected_image_name: str | None = None

    # =====================================================
    # File picker
    # =====================================================

    file_picker = ft.FilePicker()
    page.services.append(file_picker)

    # =====================================================
    # Search controls
    # =====================================================

    field = ft.TextField(
        label="Describe the image",
        hint_text="e.g. A red car parked near a beach",
        expand=True,
    )

    results = ft.GridView(
    expand=True,
    max_extent=180,
    child_aspect_ratio=0.8,  # More vertical space for the score
    spacing=10,
    run_spacing=10,
)

    search_status = ft.Text(
        size=12,
        color=ft.Colors.GREY_400,
    )

    text_search_button = ft.IconButton(
        icon=ft.Icons.SEARCH,
        tooltip="Search by text",
    )

    # =====================================================
    # Image preview
    # =====================================================

    image_preview = ft.Container(
        height=135,
        expand=True,
        border=ft.Border.all(1, ft.Colors.GREY_700),
        border_radius=10,
        alignment=ft.Alignment.CENTER,
        content=ft.Column(
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            alignment=ft.MainAxisAlignment.CENTER,
            spacing=6,
            controls=[
                ft.Icon(
                    ft.Icons.IMAGE_SEARCH,
                    size=30,
                    color=ft.Colors.GREY_400,
                ),
                ft.Text(
                    "No image selected",
                    size=13,
                    color=ft.Colors.GREY_400,
                ),
                ft.Text(
                    "Choose an image to find similar images",
                    size=11,
                    color=ft.Colors.GREY_500,
                ),
            ],
        ),
    )

    choose_image_button = ft.Button(
        content="Choose image",
        icon=ft.Icons.UPLOAD_FILE,
    )

    image_search_button = ft.Button(
        content="Find similar",
        icon=ft.Icons.SEARCH,
        disabled=True,
    )

    # =====================================================
    # Result rendering
    # =====================================================

    def result_image(payload):

        sha = payload.get("sha")

        asset = original_asset(sha) if isinstance(sha, str) else None

        if asset:
            return ft.Image(
                src=asset,
                height=180,
                fit=ft.BoxFit.COVER,
            )

        source = payload.get("source")

        if isinstance(source, str) and source.startswith(
            ("http://", "https://")
        ):
            return ft.Image(
                src=source,
                height=180,
                fit=ft.BoxFit.COVER,
            )

        return ft.Container(
            height=180,
            alignment=ft.Alignment.CENTER,
            content=ft.Text(
                "Image unavailable",
                color=ft.Colors.GREY_400,
                size=12,
            ),
        )

    def display_hits(hits):

        results.controls = [
            ft.Column(
                spacing=5,
                controls=[
                    result_image(payload),
                    ft.Text(
                        f"Similarity: {score:.3f}",
                        size=11,
                        color=ft.Colors.GREY_400,
                    ),
                ],
            )
            for score, payload in hits
        ] or [
            ft.Text(
                "No results found",
                color=ft.Colors.GREY_400,
            )
        ]

        search_status.value = f"{len(hits)} results found"

    # =====================================================
    # Loading state
    # =====================================================

    def set_busy(busy: bool):

        text_search_button.disabled = busy
        choose_image_button.disabled = busy

        image_search_button.disabled = (
            busy or selected_image is None
        )

        if busy:
            search_status.value = "Searching..."

        page.update()

    # =====================================================
    # Text search
    # =====================================================

    async def do_search(e):

        query = (field.value or "").strip()

        if not query:
            return

        set_busy(True)

        try:
            vec = await client.embed_query(query)

            hits = await qdrant.search(vec)

            logger.info(
                "Text search returned %d results",
                len(hits),
            )

            display_hits(hits)

        except Exception as ex:

            logger.exception(
                "Text search failed for query '%s'",
                query,
            )

            search_status.value = "Search failed"

            results.controls = [
                ft.Text(f"Search failed: {ex}")
            ]

        finally:
            set_busy(False)

    # =====================================================
    # Select image
    # =====================================================

    async def pick_image(e):

        nonlocal selected_image, selected_image_name

        try:
            files = await file_picker.pick_files(
                allow_multiple=False,
                file_type=ft.FilePickerFileType.CUSTOM,
                allowed_extensions=[
                    "jpg",
                    "jpeg",
                    "png",
                    "webp",
                    "bmp",
                ],
                with_data=True,
            )

            if not files:
                return

            file = files[0]

            # Read image bytes
            image_data = file.bytes

            # Fallback for native platforms
            if image_data is None and file.path:
                image_data = Path(file.path).read_bytes()

            if not image_data:
                raise ValueError("Unable to read selected image")

            selected_image = image_data
            selected_image_name = file.name

            # Update preview
            image_preview.content = ft.Row(
                spacing=12,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                controls=[
                    ft.Image(
                        src=selected_image,
                        width=110,
                        height=110,
                        fit=ft.BoxFit.CONTAIN,
                    ),

                    ft.Column(
                        expand=True,
                        spacing=5,
                        controls=[
                            ft.Text(
                                selected_image_name,
                                size=12,
                                weight=ft.FontWeight.BOLD,
                                max_lines=2,
                            ),
                            ft.Text(
                                f"{len(selected_image) / (1024 * 1024):.2f} MB",
                                size=11,
                                color=ft.Colors.GREY_400,
                            ),
                        ],
                    ),

                    ft.IconButton(
                        icon=ft.Icons.CLOSE,
                        tooltip="Remove image",
                        on_click=remove_image,
                    ),
                ],
            )

            image_search_button.disabled = False

            search_status.value = "Image ready for search"

        except Exception as ex:

            logger.exception("Image selection failed")

            search_status.value = f"Image selection failed: {ex}"

        

    # =====================================================
    # Remove selected image
    # =====================================================

    async def remove_image(e):

        nonlocal selected_image, selected_image_name

        selected_image = None
        selected_image_name = None

        image_preview.content = ft.Column(
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            alignment=ft.MainAxisAlignment.CENTER,
            spacing=6,
            controls=[
                ft.Icon(
                    ft.Icons.IMAGE_SEARCH,
                    size=30,
                    color=ft.Colors.GREY_400,
                ),
                ft.Text(
                    "No image selected",
                    size=13,
                    color=ft.Colors.GREY_400,
                ),
                ft.Text(
                    "Choose an image to find similar images",
                    size=11,
                    color=ft.Colors.GREY_500,
                ),
            ],
        )

        image_search_button.disabled = True

        search_status.value = ""

       
    # =====================================================
    # Image search
    # =====================================================

    async def do_image_search(e):

        if selected_image is None or selected_image_name is None:
            return

        set_busy(True)

        try:
            vec = await client.embed_image(
                selected_image_name,
                selected_image,
            )

            hits = await qdrant.search(vec)

            logger.info(
                "Image search returned %d results",
                len(hits),
            )

            display_hits(hits)

        except Exception as ex:

            logger.exception(
                "Image search failed for '%s'",
                selected_image_name,
            )

            search_status.value = "Image search failed"

            results.controls = [
                ft.Text(f"Image search failed: {ex}")
            ]

        finally:
            set_busy(False)

    # =====================================================
    # Event handlers
    # =====================================================

    field.on_submit = do_search

    text_search_button.on_click = do_search
    choose_image_button.on_click = pick_image
    image_search_button.on_click = do_image_search

    # =====================================================
    # Text search panel
    # =====================================================

    text_panel = ft.Container(
        padding=16,
        border=ft.Border.all(1, ft.Colors.GREY_800),
        border_radius=12,
        content=ft.Column(
            spacing=12,
            controls=[
                ft.Row(
                    controls=[
                        ft.Icon(
                            ft.Icons.TEXT_FIELDS,
                            color=ft.Colors.BLUE_300,
                        ),
                        ft.Text(
                            "Search by text",
                            size=16,
                            weight=ft.FontWeight.BOLD,
                        ),
                    ],
                ),

                ft.Text(
                    "Describe what you're looking for.",
                    size=12,
                    color=ft.Colors.GREY_400,
                ),

                ft.Row(
                    controls=[
                        field,
                        text_search_button,
                    ],
                ),
            ],
        ),
    )

    # =====================================================
    # Image search panel
    # =====================================================

    image_panel = ft.Container(
        padding=16,
        border=ft.Border.all(1, ft.Colors.GREY_800),
        border_radius=12,
        content=ft.Column(
            spacing=12,
            controls=[
                ft.Row(
                    controls=[
                        ft.Icon(
                            ft.Icons.IMAGE_SEARCH,
                            color=ft.Colors.BLUE_300,
                        ),
                        ft.Text(
                            "Search by image",
                            size=16,
                            weight=ft.FontWeight.BOLD,
                        ),
                    ],
                ),

                ft.Text(
                    "Upload an image to find visually similar images.",
                    size=12,
                    color=ft.Colors.GREY_400,
                ),

                image_preview,

                ft.Row(
                    controls=[
                        choose_image_button,
                        image_search_button,
                    ],
                    wrap=True,
                ),
            ],
        ),
    )

    # Both search panels
    search_panels = ft.ResponsiveRow(
        spacing=12,
        run_spacing=12,
        controls=[
            ft.Container(
                col={"sm": 12, "md": 6},
                content=text_panel,
            ),
            ft.Container(
                col={"sm": 12, "md": 6},
                content=image_panel,
            ),
        ],
    )

    # Toggle buttons
    show_search_button = ft.Button(
        content="Show search",
        icon=ft.Icons.EXPAND_MORE,
        visible=False,
    )

    hide_search_button = ft.Button(
        content="Hide search",
        icon=ft.Icons.EXPAND_LESS,
    )

    def toggle_search(e):
        search_panels.visible = not search_panels.visible

        show_search_button.visible = not search_panels.visible
        hide_search_button.visible = search_panels.visible
        page.update()

       
    show_search_button.on_click = toggle_search
    hide_search_button.on_click = toggle_search


    # =====================================================
    # Final layout
    # =====================================================

    return  ft.Column(
    expand=True,
    spacing=12,
    scroll=ft.ScrollMode.AUTO,
    controls=[
        ft.Row(
            controls=[
                ft.Column(
                    spacing=2,
                    expand=True,
                    controls=[
                        ft.Text(
                            "Search images",
                            size=22,
                            weight=ft.FontWeight.BOLD,
                        ),
                        ft.Text(
                            "Find images using text or visual examples.",
                            size=12,
                            color=ft.Colors.GREY_400,
                        ),
                    ],
                ),
                show_search_button,
                hide_search_button,
            ],
        ),

        search_panels,

        ft.Divider(color=ft.Colors.GREY_800),

        ft.Row(
            controls=[
                ft.Text(
                    "Results",
                    size=17,
                    weight=ft.FontWeight.BOLD,
                ),
                ft.Container(expand=True),
                search_status,
            ],
        ),

        results,
    ],
)

async def hydrate_library():
    """Fill the library from Qdrant so indexed images survive a restart."""
    try:
        payloads = await asyncio.wait_for(qdrant.list_payloads(), timeout=10)
    except Exception:
        logger.exception("Could not load the image library from Qdrant")
        return

    for payload in payloads:
        sha = payload.get("sha")
        if not isinstance(sha, str) or not sha:
            continue
        name = payload.get("name") if isinstance(payload.get("name"), str) else "image"
        source = payload.get("source") if isinstance(payload.get("source"), str) else ""
        url = source if source.startswith(("http://", "https://")) else None
        state.items[sha] = ImageItem(name=name or "image", url=url, sha=sha, status=Status.DONE)


# ---------- main ----------
async def main(page: ft.Page):
    page.title = "Image Search"
    page.theme_mode = ft.ThemeMode.DARK
    page.add(ft.SafeArea(expand=True, content=ft.Tabs(
        length=3, expand=True,
        content=ft.Column(expand=True, controls=[
            ft.TabBar(tabs=[ft.Tab(label=ft.Text("Search")),
                            ft.Tab(label=ft.Text("Add Images")),
                            ft.Tab(label=ft.Text("Library"))]),
            ft.TabBarView(expand=True, controls=[
                SearchTab(page), AddTab(page), LibraryTab(page),
            ]),
        ]),
    )))
    await hydrate_library()
    state.notify()

if __name__ == "__main__":
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    ft.run(main, assets_dir=str(ASSETS_DIR), upload_dir="assets/uploads")