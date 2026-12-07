from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.orm import Session

from app.db.models import ApiOperation
from app.services.retrieval import RetrievedOperation, search_operations


@dataclass(frozen=True, slots=True)
class PlaybookStepTemplate:
    search_hint: str
    path_keywords: tuple[str, ...]
    desired_fields: tuple[str, ...]
    step_note: str
    optional: bool = False


@dataclass(frozen=True, slots=True)
class PlaybookDef:
    playbook_id: str
    title: str
    triggers: tuple[str, ...]
    steps: tuple[PlaybookStepTemplate, ...]
    planner_rule: str
    explainer_guide: str


@dataclass(slots=True)
class MatchedPlaybook:
    playbook_id: str
    title: str
    steps: list[dict[str, Any]]
    extra_operations: list[ApiOperation] = field(default_factory=list)
    prompt_guide: dict[str, Any] = field(default_factory=dict)
    explainer_guide: str = ""


PLAYBOOKS: tuple[PlaybookDef, ...] = (
    PlaybookDef(
        playbook_id="project_sizing_comparison",
        title="Project Sizing & Ranking Comparison",
        triggers=(
            "biggest",
            "largest",
            "smallest",
            "most expensive",
            "highest budget",
            "longest project",
            "compare projects",
            "rank projects",
        ),
        steps=(
            PlaybookStepTemplate(
                search_hint="read projects list project summary budget duration",
                path_keywords=("/project",),
                desired_fields=(
                    "ObjectId",
                    "Id",
                    "Name",
                    "Status",
                    "CurrentBudget",
                    "OriginalBudget",
                    "SummaryPlannedCost",
                    "SummaryAtCompletionTotalCost",
                    "SummaryPlannedDuration",
                    "SummaryActivityCount",
                ),
                step_note="Fetch primary project rows with quantitative summary fields; omit Filter and OrderBy.",
            ),
        ),
        planner_rule="Fetch primary project rows with numeric summary fields; omit Filter/OrderBy so backend ranks all returned records accurately.",
        explainer_guide="Use pre-computed `analytical_highlights` and returned metrics to rank projects across Cost/Budget, Duration, and Activity Count without estimating missing values.",
    ),
    PlaybookDef(
        playbook_id="project_estimation_cost",
        title="Project Estimation & Cost Overview",
        triggers=(
            "estimation",
            "estimate",
            "costing",
            "project budget",
            "forecast cost",
            "eac",
            "etc",
        ),
        steps=(
            PlaybookStepTemplate(
                search_hint="read project cost budget planned actual summary",
                path_keywords=("/project",),
                desired_fields=(
                    "ObjectId",
                    "Id",
                    "Name",
                    "Status",
                    "CurrentBudget",
                    "OriginalBudget",
                    "SummaryPlannedCost",
                    "SummaryActualTotalCost",
                    "SummaryRemainingTotalCost",
                    "SummaryAtCompletionTotalCost",
                    "SummaryPlannedDuration",
                    "SummaryRemainingDuration",
                ),
                step_note="Pull project-level cost, budget, and duration summary fields for the target project (or all projects if unspecified).",
            ),
            PlaybookStepTemplate(
                search_hint="read project expenses cost",
                path_keywords=("/projectexpense", "/expense", "/resourceassignment"),
                desired_fields=("ObjectId", "Name", "PlannedCost", "ActualCost", "RemainingCost", "ProjectObjectId"),
                step_note="Optional step: query expenses/assignments filtered by `ProjectObjectId :eq: <int>` only if detailed cost breakdown is requested.",
                optional=True,
            ),
        ),
        planner_rule="Start with project cost/budget/duration summary metrics; chain child expense/assignment endpoints by ProjectObjectId only if deeper line-item breakdown is needed.",
        explainer_guide="Group figures clearly into Cost/Budget, Schedule/Duration, and Breakdown items; copy values strictly from API outputs without inventing calculations.",
    ),
    PlaybookDef(
        playbook_id="schedule_quality_health",
        title="Schedule Health & Delay Diagnostics",
        triggers=(
            "schedule health",
            "health check",
            "quality audit",
            "dcma",
            "why delayed",
            "schedule delay",
            "critical path",
            "negative float",
        ),
        steps=(
            PlaybookStepTemplate(
                search_hint="read projects schedule status dates float summary",
                path_keywords=("/project",),
                desired_fields=(
                    "ObjectId",
                    "Id",
                    "Name",
                    "Status",
                    "DataDate",
                    "PlannedStartDate",
                    "MustFinishByDate",
                    "ScheduledFinishDate",
                    "SummaryPlannedDuration",
                    "SummaryRemainingDuration",
                    "SummaryTotalFloat",
                    "SummaryScheduleVarianceByCost",
                ),
                step_note="First fetch project-level schedule dates, DataDate, and variance metrics (filter by Id or Name if specified).",
            ),
            PlaybookStepTemplate(
                search_hint="read activities float dates critical status",
                path_keywords=("/activity",),
                desired_fields=(
                    "ObjectId",
                    "Id",
                    "Name",
                    "Status",
                    "Type",
                    "TotalFloat",
                    "RemainingDuration",
                    "PlannedFinishDate",
                    "FinishDate",
                    "ProjectObjectId",
                ),
                step_note="Only after obtaining ProjectObjectId, query activities scoped with `Filter: ProjectObjectId :eq: <int>` (never scan /activity unfiltered).",
                optional=True,
            ),
        ),
        planner_rule="Always resolve ProjectObjectId from the project resource first; never run an unfiltered scan across /activity.",
        explainer_guide="Report DataDate, float/variance highlights, and critical/delayed counts verbatim from returned records.",
    ),
    PlaybookDef(
        playbook_id="milestone_progress_tracker",
        title="Milestone & Tightest Deadline Tracker",
        triggers=(
            "milestone",
            "milestones",
            "tight deadline",
            "tightest deadline",
            "earliest deadline",
            "upcoming deadline",
            "deliverables",
        ),
        steps=(
            PlaybookStepTemplate(
                search_hint="read wbs milestone dates status",
                path_keywords=("/wbsmilestone",),
                desired_fields=("ObjectId", "Name", "StartDate", "FinishDate", "Status", "ProjectObjectId", "WBSObjectId"),
                step_note="Use for WBS milestone items scoped by ProjectObjectId.",
                optional=True,
            ),
            PlaybookStepTemplate(
                search_hint="read projects finish date must finish deadline",
                path_keywords=("/project",),
                desired_fields=("ObjectId", "Id", "Name", "Status", "StartDate", "FinishDate", "MustFinishByDate", "ScheduledFinishDate"),
                step_note="For project-level deadline comparisons, request date Fields cleanly and omit Filter/OrderBy on computed dates.",
            ),
        ),
        planner_rule="For project-level deadlines, omit Filter/OrderBy on derived FinishDate; for milestone lists, filter activities/wbsMilestones by ProjectObjectId.",
        explainer_guide="Compare returned dates directly using pre-sorted highlights and state exact project/milestone IDs and dates.",
    ),
    PlaybookDef(
        playbook_id="baseline_variance_review",
        title="Baseline Variance & Slip Review",
        triggers=(
            "baseline",
            "variance",
            "slipped",
            "what changed",
            "behind baseline",
        ),
        steps=(
            PlaybookStepTemplate(
                search_hint="read baseline project variance summary",
                path_keywords=("/baselineproject", "/project"),
                desired_fields=(
                    "ObjectId",
                    "Id",
                    "Name",
                    "OriginalProjectObjectId",
                    "CurrentBaselineProjectObjectId",
                    "SummaryBaselineStartDate",
                    "SummaryBaselineFinishDate",
                    "SummaryFinishDateVariance",
                    "SummaryTotalCostVariance",
                    "SummarySchedulePercentComplete",
                ),
                step_note="Inspect current project variance summary fields or baseline project records.",
            ),
        ),
        planner_rule="Prefer project SummaryBaseline*/Variance fields before scanning baseline activities.",
        explainer_guide="Present planned/baseline vs current variance metrics side by side without inventing missing baseline records.",
    ),
    PlaybookDef(
        playbook_id="resource_workload_summary",
        title="Resource Allocation & Workload Overview",
        triggers=(
            "who is assigned",
            "workload",
            "resource loading",
            "resource assignment",
            "staffing",
            "labor units",
        ),
        steps=(
            PlaybookStepTemplate(
                search_hint="read resource assignment units cost project activity",
                path_keywords=("/resourceassignment", "/resource"),
                desired_fields=(
                    "ObjectId",
                    "ActivityId",
                    "ResourceId",
                    "ResourceName",
                    "PlannedUnits",
                    "ActualUnits",
                    "RemainingUnits",
                    "PlannedCost",
                    "ProjectObjectId",
                ),
                step_note="Scope resource assignment reads by `ProjectObjectId :eq: <int>` after resolving the project.",
            ),
        ),
        planner_rule="Resolve ProjectObjectId first if a project is named, then query resource assignment metrics.",
        explainer_guide="Summarize resource names, planned/actual/remaining units, and costs cleanly in a table.",
    ),
)


def _known_fields_for_op(op: ApiOperation) -> list[str]:
    schema = op.response_schema or {}
    item_schema = None
    if schema.get("type") == "array" and isinstance(schema.get("items"), dict):
        item_schema = schema["items"]
    elif schema.get("type") == "object":
        item_schema = schema
    props = item_schema.get("properties") if isinstance(item_schema, dict) else None
    keys = [str(k) for k in props.keys()] if isinstance(props, dict) else []
    learned = op.learned_fields or {}
    if isinstance(learned, dict):
        disallowed = {str(x).lower() for x in (learned.get("disallowed_fields") or [])}
        extra = [str(x) for x in (learned.get("fields") or []) if str(x).strip()]
        keys = [k for k in dict.fromkeys([*keys, *extra]) if k.lower() not in disallowed]
    return keys


def _bind_step_operation(
    db: Session,
    *,
    template: PlaybookStepTemplate,
    system_name: str,
    candidates: list[RetrievedOperation],
) -> ApiOperation | None:
    """Resolve a playbook step dynamically to an ingested GET operation (never hardcoded)."""
    for hit in candidates:
        op = hit.operation
        if op.http_method.upper() != "GET":
            continue
        p_low = op.endpoint_path.lower().rstrip("/")
        if any(p_low == kw or p_low.endswith(kw) for kw in template.path_keywords):
            return op

    searched = search_operations(
        db,
        query=template.search_hint,
        mode="hybrid",
        system_name=system_name,
        http_method="GET",
        limit=5,
    )
    for hit in searched:
        op = hit.operation
        p_low = op.endpoint_path.lower().rstrip("/")
        if any(p_low == kw or p_low.endswith(kw) for kw in template.path_keywords):
            return op
    return searched[0].operation if searched else None


def resolve_playbook_for_query(
    db: Session,
    *,
    query: str,
    system_name: str,
    candidates: list[RetrievedOperation],
) -> MatchedPlaybook | None:
    """Match a broad business query to a declarative workflow playbook bound dynamically to ingested ops."""
    lowered = query.lower().strip()
    if not lowered:
        return None

    best_pb: PlaybookDef | None = None
    best_score = 0
    for pb in PLAYBOOKS:
        score = sum(
            len(trig.split()) + 1
            for trig in pb.triggers
            if re.search(rf"\b{re.escape(trig)}\b", lowered)
        )
        if score > best_score:
            best_score = score
            best_pb = pb

    if best_pb is None or best_score <= 0:
        return None

    existing_ids = {c.operation.id for c in candidates}
    extra_ops: list[ApiOperation] = []
    bound_steps: list[dict[str, Any]] = []

    for step_tpl in best_pb.steps:
        op = _bind_step_operation(
            db,
            template=step_tpl,
            system_name=system_name,
            candidates=candidates,
        )
        if op is None:
            continue
        if op.id not in existing_ids and op.id not in {e.id for e in extra_ops}:
            extra_ops.append(op)
        known = _known_fields_for_op(op)
        known_low = {k.lower(): k for k in known}
        verified_fields = [
            known_low[f.lower()]
            for f in step_tpl.desired_fields
            if f.lower() in known_low
        ]
        if not verified_fields and known:
            verified_fields = known[:8]
        bound_steps.append(
            {
                "op": op.operation_id,
                "path": op.endpoint_path,
                "fields": verified_fields,
                "optional": step_tpl.optional,
                "note": step_tpl.step_note,
            }
        )

    if not bound_steps:
        return None

    return MatchedPlaybook(
        playbook_id=best_pb.playbook_id,
        title=best_pb.title,
        steps=bound_steps,
        extra_operations=extra_ops,
        prompt_guide={
            "id": best_pb.playbook_id,
            "steps": bound_steps,
            "rule": best_pb.planner_rule,
        },
        explainer_guide=best_pb.explainer_guide,
    )
