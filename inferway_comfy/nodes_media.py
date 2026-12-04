"""Inferway native ComfyUI image nodes (Studio L3, C2)."""

from __future__ import annotations

from typing import Any

from comfy_api.latest import io

from .credentials import image_aspect_choices, image_model_choices, profile_choices
from .model_discovery import ROUTE_IMAGE, ROUTE_IMAGE_ASPECTS
from .remote_combo import remote_combo_options
from .runtime import execute_image_generate


class InferwayImageGenerate(io.ComfyNode):
    """Generate one image from any published image model in the catalog."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="InferwayImageGenerate",
            display_name="Inferway Image Generate",
            category="Inferway",
            description="Generate an image from the published image catalog",
            hidden=[io.Hidden.unique_id],
            inputs=[
                io.Combo.Input(
                    "model",
                    options=image_model_choices(),
                    default="",
                    # Local mode fetches the customer's published image models.
                    # Hosted mode keeps the models the run's graph uses (the
                    # gateway bound each one before run creation) and a plain
                    # combo, so the Studio slot table stays unchanged.
                    **remote_combo_options(ROUTE_IMAGE),
                    tooltip="Model identifier",
                ),
                io.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    tooltip="Generation prompt text",
                ),
                io.Combo.Input(
                    "aspect_ratio",
                    options=image_aspect_choices(),
                    default="",
                    # The ratios are the reduced width:height of the published
                    # image sizes; local mode reads them from the same answer.
                    **remote_combo_options(ROUTE_IMAGE_ASPECTS),
                    tooltip="Frame aspect ratio",
                ),
                io.Combo.Input(
                    "profile",
                    options=profile_choices(),
                    default="default",
                    tooltip=(
                        "API key profile. Add or switch keys: "
                        "Settings → Inferway, or the Inferway menu."
                    ),
                ),
            ],
            outputs=[
                io.Image.Output("image", tooltip="Generated image"),
            ],
            is_output_node=True,
        )

    @classmethod
    def fingerprint_inputs(cls, **kwargs: Any) -> Any:
        return float("nan")

    @classmethod
    async def execute(
        cls,
        model: str = "",
        prompt: str = "",
        aspect_ratio: str = "",
        profile: str = "default",
        **kwargs: Any,
    ) -> io.NodeOutput:
        image = await execute_image_generate(
            model=model,
            prompt=prompt,
            aspect_ratio=aspect_ratio,
            profile=profile,
            **kwargs,
        )
        return io.NodeOutput(image)
