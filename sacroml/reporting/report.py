"""Code for automatic report generation."""

from __future__ import annotations

import datetime as dt
import json
import os
import re
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from jinja2 import Environment, FileSystemLoader

from sacroml.reporting.models import (
    ReportAttackCategory,
    ReportAttackType,
    ReportExperiment,
    ReportInstance,
    ReportMetric,
    ReportParameter,
    ReportParameterInstance,
    ReportResult,
)
from sacroml.reporting.visualisations import ROCPlot

NON_METRIC_FIELDS = {"details", "arrays_file"}


def _write_default_config(path: Path) -> str:
    """Write a default report config and return the path."""
    report_config: dict[str, str] = {
        "author": "Your Name",
        "project_name": "Example Privacy Report",
        "project_blurb": "This is a minimal example report.",
        "recommendations": "Review model performance and privacy trade-offs.",
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(report_config, f)
    return str(path)


def create_report(output_dir: str, config: str | None, report_dir: str) -> None:
    """Create a formatted report from attack output JSON and a YAML config."""
    report_yaml = config or _write_default_config(Path(report_dir) / "report.yaml")

    # Create report
    report = Report(
        report_json=os.path.join(output_dir, "report.json"),
        report_yaml=report_yaml,
    )

    report.render_visualisations(output_dir)

    output = report.render_report(template_name="report.md.j2", output_dir=report_dir)

    os.makedirs(report_dir, exist_ok=True)
    out_path = os.path.join(report_dir, "report.md")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(output)

    print(f"Report written to {out_path}")


class Report:
    """
    Top-level report orchestrator.

    Responsible for:
    - Loading report data (JSON/YAML)
    - Constructing domain objects (metrics, experiments, etc.)
    - Rendering the final report via Jinja templates
    """

    def __init__(self, report_json: str, report_yaml: str) -> None:
        """
        Initialise the report.

        Parameters
        ----------
        report_json : str
            Path to the report JSON file.

        report_yaml : str
            Path to the configuration YAML file.
        """
        self.report_dict: dict[str, Any] = self.load_report_json(report_json)
        self.report_config: dict[str, Any] = self.load_report_yaml(report_yaml)

        self.report_dir = Path(report_json).parent

        self.report_md: str | None = None
        self.report_output_folder_name: str | None = None
        self.timestamp: dt.datetime = dt.datetime.now()

        self.consume_report_json()
        self.consume_config()

    # ---------------------------------------------------------------------
    # Loaders
    # ---------------------------------------------------------------------

    def load_report_json(self, report_json: str) -> dict[str, Any]:
        """Load JSON report file."""
        with open(report_json, encoding="utf-8") as f:
            return json.load(f)

    def load_report_yaml(self, report_yaml: str) -> dict[str, Any]:
        """Load YAML configuration file."""
        with open(report_yaml, encoding="utf-8") as f:
            return yaml.safe_load(f)

    # ---------------------------------------------------------------------
    # Processing helpers
    # ---------------------------------------------------------------------

    def process_parameter(self, id: str, data: dict[str, Any]) -> ReportParameter:
        """Create a report parameter from catalog data."""
        return ReportParameter(
            name=id,
            label=data["label"],
            description=data["description"],
        )

    def process_attack_category(
        self,
        id: str,
        data: dict[str, Any],
    ) -> ReportAttackCategory:
        """Create an attack category from catalog data."""
        return ReportAttackCategory(
            name=id,
            label=data["label"],
            description=data["description"],
            order=int(data["order"]),
        )

    def process_attack_type(
        self,
        id: str,
        data: dict[str, Any],
    ) -> ReportAttackType:
        """Create an attack type from catalog data."""
        return ReportAttackType(
            name=id,
            label=data["label"],
            description=data["description"],
            category=self.categories.get(data["attack_category"]),
            parameters={
                k: self.process_parameter(k, v)
                for k, v in data["attack_params"].items()
            },
            key_metrics={x: self.resolve_metric(x) for x in data["key_metrics"]},
        )

    def process_parameter_instance(
        self,
        id: str,
        data: Any,
    ) -> ReportParameterInstance:
        """Create a report parameter instance from attack logs."""
        return ReportParameterInstance(
            parameter=self.parameters.get(id),
            value=data,
        )

    def process_result(self, id: str, data: Any) -> ReportResult:
        """Create a report result from attack logs."""
        return ReportResult(
            metric=self.resolve_metric(id),
            value=data,
        )

    def process_instance(
        self,
        id: str,
        data: dict[str, Any],
    ) -> ReportInstance:
        """Create a report instance from attack logs."""
        results = {}

        for k, v in data.items():
            if k in NON_METRIC_FIELDS:
                continue

            results[k] = self.process_result(k, v)

        arrays_file = data.get("arrays_file")

        if arrays_file:
            arrays = np.load(self.report_dir / arrays_file)

            for key in arrays.files:
                results[key] = self.process_result(
                    key,
                    arrays[key].tolist(),
                )

        return ReportInstance(
            id=id,
            number=int(id.rsplit("_", maxsplit=1)[-1]),
            results=results,
        )

    def process_experiment(
        self,
        id: str,
        data: dict[str, Any],
    ) -> ReportExperiment:
        """Create a report experiment from attack logs."""
        return ReportExperiment(
            id=id,
            log_time=data["log_time"],
            attack_type=self.attack_types.get(data["metadata"]["attack_name"]),
            description=None,
            parameters={
                k: self.process_parameter_instance(k, v)
                for k, v in data["metadata"]["attack_params"].items()
            },
            instances={
                k: self.process_instance(k, v)
                for k, v in data["attack_experiment_logger"][
                    "attack_instance_logger"
                ].items()
            },
            global_metrics={
                k: self.process_result(k, v)
                for k, v in data["metadata"].get("global_metrics", {}).items()
                if k not in NON_METRIC_FIELDS
            },
        )

    def resolve_metric(self, id: str) -> ReportMetric:
        """Resolve a metric by ID, including pattern-matched metrics."""
        if id in self.metrics:
            return self.metrics[id]

        for entry in self.pattern_metrics:
            if entry["regex"].match(id):
                pm = entry["definition"]

                return ReportMetric(
                    name=id,
                    label=pm["label_template"].format(metric_name=id),
                    description=pm["description"],
                    units=pm.get("units"),
                    higher_is_better=pm.get("higher_is_better"),
                    category=pm.get("category"),
                    typical_range=pm.get("typical_range"),
                    notes=pm.get("notes"),
                    allowed_aggregations=pm["allowed_aggregations"],
                )

        raise KeyError(f"Metric '{id}' not found")

    def process_metric(self, id: str, data: dict[str, Any]) -> ReportMetric:
        """Create a report metric from catalog."""
        return ReportMetric(
            name=id,
            label=data["label"],
            description=data["description"],
            units=data["units"],
            higher_is_better=data["higher_is_better"],
            category=data["category"],
            typical_range=data["typical_range"],
            notes=data["notes"],
            allowed_aggregations=data["allowed_aggregations"],
        )

    # ---------------------------------------------------------------------
    # Build model
    # ---------------------------------------------------------------------

    def consume_report_json(self) -> None:
        """Construct all domain objects from raw JSON."""
        self.report_schema_version = self.report_dict["report_schema_version"]

        self.metrics = {
            k: self.process_metric(k, v)
            for k, v in self.report_dict["metric_catalog"]["metrics"].items()
        }

        self.pattern_metrics = [
            {"regex": re.compile(pm["pattern"]), "definition": pm}
            for pm in self.report_dict["metric_catalog"].get("pattern_metrics", [])
        ]

        self.parameters = {
            k: self.process_parameter(k, v)
            for k, v in self.report_dict["parameter_catalog"]["parameters"].items()
        }

        self.categories = {
            k: self.process_attack_category(k, v)
            for k, v in self.report_dict["attack_category_catalog"][
                "categories"
            ].items()
        }

        self.attack_types = {
            k: self.process_attack_type(k, v)
            for k, v in self.report_dict["attack_catalog"]["attacks"].items()
        }

        self.experiments = {}

        for exp_id, exp_data in self.report_dict["attacks"].items():
            attack_name = exp_data["metadata"].get("attack_name", "")

            if attack_name == "Attribute inference attack":
                print(f"Skipping unsupported attack: {exp_id}")
                continue

            self.experiments[exp_id] = self.process_experiment(exp_id, exp_data)

    def consume_config(self) -> None:
        """Load report-level metadata."""
        self.author: str = self.report_config["author"]
        self.project_name: str = self.report_config["project_name"]
        self.project_blurb: str = self.report_config.get(
            "project_blurb",
            "*Add some explanation or background to introduce the project*",
        )
        self.recommendations: str = self.report_config.get(
            "recommendations",
            "*Add user recommendations here*",
        )

    # ---------------------------------------------------------------------
    # Render visualisations
    # ---------------------------------------------------------------------

    def render_visualisations(self, output_dir: str) -> None:
        """
        Generate and save visualisation plots for all experiments.

        This method instantiates the configured visualisation classes for each
        experiment, filters them based on applicability, and then generates
        the corresponding plots. Generated visualisations are stored on each
        experiment instance and written to disk.

        Parameters
        ----------
        output_dir : str
            Root directory where visualisation images should be written.
            A ``figures`` subdirectory will be created within this path.

        Returns
        -------
        None
        """
        figures_dir = os.path.join(output_dir, "figures")
        os.makedirs(figures_dir, exist_ok=True)

        visualisation_classes = [ROCPlot]

        for experiment in self.experiments.values():
            experiment.visualisations = []

            for vis_cls in visualisation_classes:
                vis = vis_cls(experiment)

                if vis.visualisation_applies_to_experiment():
                    vis.plot(output_dir=figures_dir)
                    experiment.visualisations.append(vis)

    # ---------------------------------------------------------------------
    # Jinja rendering
    # ---------------------------------------------------------------------

    def create_jinja_env(self) -> Environment:
        """Create Jinja environment."""
        templates_dir = resources.files("sacroml.reporting") / "templates"

        return Environment(
            loader=FileSystemLoader(str(templates_dir)),
            autoescape=False,  # noqa: S701 - generating Markdown, not HTML
            trim_blocks=True,
            lstrip_blocks=True,
        )

    def render_report(
        self,
        template_name: str,
        output_dir: str,
    ) -> str:
        """
        Render the report using a Jinja template.

        Parameters
        ----------
        template_name : str
            Name of the template file.

        output_dir : str
            Output directory.

        Returns
        -------
        str
            Rendered report content.
        """
        env = self.create_jinja_env()
        template = env.get_template(template_name)

        return template.render(
            report=self,
            output_dir=output_dir,
        )
