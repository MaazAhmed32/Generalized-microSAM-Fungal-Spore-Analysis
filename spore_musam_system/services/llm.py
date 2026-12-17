from __future__ import annotations

import json

try:
    from groq import Groq
except Exception:
    Groq = None

from ..utils.io import read_json


class LLMService:
    def __init__(self, api_key: str, model_name: str, fungal_knowledge_path):
        self.client = Groq(api_key=api_key) if (Groq is not None and api_key) else None
        self.model_name = model_name
        self.knowledge_path = fungal_knowledge_path

    @staticmethod
    def _fallback_report(summary: dict) -> dict:
        stats = summary.get("class_statistics", {})
        dominant = max(stats.items(), key=lambda kv: kv[1].get("count", 0))[0] if stats else None
        s = summary.get("summary", {})
        total = s.get("total_instances", 0)
        backend = s.get("segmentation_backend_used", "unknown")
        image_summary = f"Detected {total} valid spore-like instance(s) using the {backend} segmentation backend."
        if s.get("fallback_reason"):
            image_summary += " The classical fallback was used because μSAM was unavailable or failed in this environment."
        interpretations = {
            cls: {
                "count": vals.get("count", 0),
                "average_primary_length_um": vals.get("average_primary_length_um"),
                "average_primary_width_um": vals.get("average_primary_width_um"),
                "average_area_um2": vals.get("average_area_um2"),
                "average_aspect_ratio": vals.get("average_aspect_ratio"),
                "average_appendage_count": vals.get("average_appendage_count"),
            }
            for cls, vals in stats.items()
        }
        return {
            "image_summary": image_summary,
            "dominant_class": dominant,
            "class_wise_interpretation": interpretations,
            "recommended_action": "Review the overlay and measurement table, then tune morphology filters or use μSAM fine-tuning for difficult microscopy conditions.",
            "short_caption": image_summary if dominant is None else f"{image_summary} Dominant group: {dominant}.",
        }

    def _system_prompt(self) -> str:
        return (
            "You are a concise plant pathology and microscopy analysis assistant. "
            "You are given a JSON summary from a generalized fungal spore analysis pipeline. "
            "Measurements use trigger-based morphology: compact blobs use PCA/ellipse descriptors, "
            "elongated objects use extended centerline length and width profiles, and branched objects use "
            "junction-to-endpoint main-body and appendage measurements. "
            "Return only valid JSON with these keys: image_summary, dominant_class, "
            "class_wise_interpretation, recommended_action, short_caption. "
            "Do not invent species names when the input uses morphotype or spore-like object labels."
        )

    def generate_report(self, summary: dict) -> dict:
        if self.client is None:
            return self._fallback_report(summary)
        try:
            payload = {
                "analysis_summary": summary,
                "fungal_knowledge": read_json(self.knowledge_path, default={}),
            }
            completion = self.client.chat.completions.create(
                model=self.model_name,
                temperature=0.2,
                messages=[
                    {"role": "system", "content": self._system_prompt()},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False, indent=2)},
                ],
            )
            content = completion.choices[0].message.content if completion.choices else ""
            return json.loads(content.strip())
        except Exception:
            return self._fallback_report(summary)

    def chat(self, summary: dict, prior_report: dict | None, question: str) -> str:
        if self.client is None:
            q = question.lower()
            s = summary.get("summary", {})
            if "backend" in q or "musam" in q or "μsam" in q:
                return f"The requested backend was {s.get('segmentation_backend_requested')}; the backend used was {s.get('segmentation_backend_used')}. {s.get('fallback_reason') or ''}".strip()
            if "calibration" in q or "scale" in q:
                return f"The analysis used {s.get('calibration_um_per_px')} µm/px from the selected {s.get('scale_bar_um')} µm scale bar."
            if "measurement" in q or "length" in q or "width" in q or "branch" in q:
                pipelines = summary.get("pipeline_statistics", {})
                return "Measurements use the trigger-based morphology code: compact=PCA/ellipse, elongated=extended centerline, branched=junction-to-endpoint branches. Pipeline counts: " + str(pipelines)
            return prior_report.get("short_caption", "Analysis completed.") if prior_report else "Analysis completed."
        try:
            payload = {
                "analysis_summary": summary,
                "existing_report": prior_report,
                "fungal_knowledge": read_json(self.knowledge_path, default={}),
                "user_question": question,
            }
            completion = self.client.chat.completions.create(
                model=self.model_name,
                temperature=0.2,
                messages=[
                    {"role": "system", "content": "Answer only from the provided image-analysis summary. Be concise and do not invent species labels."},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False, indent=2)},
                ],
            )
            return completion.choices[0].message.content.strip() if completion.choices else ""
        except Exception:
            return prior_report.get("short_caption", "Analysis completed.") if prior_report else "Analysis completed."
