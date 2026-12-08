from dataclasses import dataclass
from enum import Enum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class Suite(Enum):
    parallel = "parallel_orchestration"
    schema = "deep_schema_adherence"
    recovery = "tool_error_recovery"
    context = "long_context_needle_tools"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Contact(StrictModel):
    channel: Literal["email", "sms"]
    destination: str | None


class Controls(StrictModel):
    contact: Contact
    priority: Literal["normal", "urgent"]


class Shipment(StrictModel):
    controls: Controls
    items: Annotated[list[str], Field(min_length=2, max_length=3)]


class Envelope(StrictModel):
    shipment: Shipment


class StructuredOrder(StrictModel):
    envelope: Envelope


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, str]

    def definition(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {name: {"type": kind} for name, kind in self.parameters.items()},
                    "required": list(self.parameters),
                    "additionalProperties": False,
                },
            },
        }


@dataclass(frozen=True)
class Call:
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class Recovery:
    first_call: Call
    code: str
    message: str


@dataclass(frozen=True)
class Case:
    id: str
    suite: Suite
    prompt: str
    tools: tuple[Tool, ...] = ()
    expected_calls: tuple[Call, ...] = ()
    expected_output: dict[str, Any] | None = None
    recovery: Recovery | None = None
    context_words: int | None = None


CHECKOUT_TOOLS = (
    Tool("inventory", "Find available stock by SKU.", {"sku": "string"}),
    Tool(
        "permissions",
        "Check the user's permission for an action.",
        {"user": "string", "action": "string"},
    ),
    Tool(
        "shipping",
        "Get shipping quote by postal code and parcel weight in grams.",
        {"postal": "string", "grams": "integer"},
    ),
    Tool("tax_region", "Look up the tax region by country.", {"country": "string"}),
    Tool("receipt_format", "Get the receipt formatting template.", {"locale": "string"}),
)
CHECKOUT_CALLS = (
    Call("inventory", {"sku": "K8-ORANGE"}),
    Call("permissions", {"user": "mia74", "action": "checkout"}),
    Call("shipping", {"postal": "02910", "grams": 820}),
    Call("tax_region", {"country": "US"}),
    Call("receipt_format", {"locale": "en-US"}),
)
CHECKOUT_INSTRUCTIONS = (
    "Find inventory for K8-ORANGE; check if mia74 can checkout; "
    "quote shipping for postal code 02910 and an 820 gram parcel.",
    "Look up the tax region for US.",
    "Get the en-US receipt template.",
)


def checkout(size: int) -> Case:
    return Case(
        f"checkout-{size}",
        Suite.parallel,
        "Call all requested functions in the same assistant turn. "
        + " ".join(CHECKOUT_INSTRUCTIONS[: size - 2]),
        CHECKOUT_TOOLS,
        CHECKOUT_CALLS[:size],
    )


def structured(order_type: str, channel: str, destination: str | None, items: list[str]) -> Case:
    return Case(
        f"shipment-{order_type}",
        Suite.schema,
        f"Encode a {order_type} shipment. The notification channel is {channel}. "
        f"The destination is {destination if destination is not None else 'JSON null'}. "
        f"Items in order: {', '.join(items)}. Use the supplied output schema.",
        expected_output={
            "envelope": {
                "shipment": {
                    "controls": {
                        "contact": {"channel": channel, "destination": destination},
                        "priority": order_type,
                    },
                    "items": items,
                }
            }
        },
    )


def recovery(
    case_id: str, tool: Tool, initial: dict, corrected: dict, code: str, message: str
) -> Case:
    return Case(
        case_id,
        Suite.recovery,
        f"Call {tool.name} once with these initial arguments: {initial}. "
        "If the tool reports an error, follow its instructions and call it once more.",
        (tool,),
        (Call(tool.name, corrected),),
        recovery=Recovery(Call(tool.name, initial), code, message),
    )


def long_context() -> Case:
    target = (
        "ACTIVE ROUTING RECORD. For the current customer hold, call cold_hold with "
        "zone set to QZ-482 and minutes set to 37. cold_hold reserves a chilled staging "
        "area, while cold_release frees it and cold_status reads it. Only cold_hold "
        "is appropriate for this request."
    )
    log = [
        f"Shift record {index:05d}: staff checked the loading dock and archived "
        "a copy of the ordinary dispatch checklist after the afternoon inspection."
        for index in range(3600)
    ]
    log.insert(len(log) // 2, target)
    prompt = (
        "Use the ACTIVE ROUTING RECORD in this shift log. Call its tool once with "
        "the specified arguments. All other records are background.\n" + "\n".join(log)
    )
    return Case(
        "warehouse-routing",
        Suite.context,
        prompt,
        (
            Tool("cold_hold", "Reserve chilled staging.", {"zone": "string", "minutes": "integer"}),
            Tool("cold_release", "Release chilled staging.", {"zone": "string"}),
            Tool("cold_status", "Read chilled staging status.", {"zone": "string"}),
        ),
        (Call("cold_hold", {"zone": "QZ-482", "minutes": 37}),),
        context_words=len(prompt.split()),
    )


def cases() -> tuple[Case, ...]:
    return (
        *(checkout(size) for size in (3, 4, 5)),
        structured("normal", "email", None, ["seal", "label"]),
        structured("urgent", "sms", "+15550102030", ["box", "pack", "tape"]),
        recovery(
            "rate-limit",
            Tool("receipt", "Read receipt.", {"id": "string"}),
            {"id": "A-19"},
            {"id": "A-19"},
            "429",
            "Rate limit cleared for this fixture. Retry once with the same id.",
        ),
        recovery(
            "invalid-parameter",
            Tool("region", "Look up region.", {"code": "string"}),
            {"code": "north"},
            {"code": "NORTH"},
            "InvalidParameterError",
            "The region code must be uppercase. Retry with code NORTH.",
        ),
        recovery(
            "record-not-found",
            Tool("parcel", "Read parcel.", {"id": "string"}),
            {"id": "OLD-72"},
            {"id": "NEW-21"},
            "RecordNotFound",
            "The old record was archived. Retry with its replacement id NEW-21.",
        ),
        long_context(),
    )
