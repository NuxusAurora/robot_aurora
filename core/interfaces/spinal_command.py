"""Commands accepted by the fixed, simulation-only G1 action library."""

from typing import Annotated, Literal

from pydantic import ConfigDict, Field, PositiveInt, TypeAdapter

from core.interfaces.robot_state import Record


class CommandRecord(Record):
    model_config = ConfigDict(revalidate_instances="always", hide_input_in_errors=True)


class StandParameters(CommandRecord):
    timeout_steps: Annotated[int, Field(ge=1, le=15_000)]


class StopParameters(CommandRecord):
    pass


class StandCommand(CommandRecord):
    action: Literal["stand"]
    parameters: StandParameters
    sequence_id: PositiveInt


class StopCommand(CommandRecord):
    action: Literal["stop", "emergency_stop"]
    parameters: StopParameters = StopParameters()
    sequence_id: PositiveInt


SpinalCommand = Annotated[StandCommand | StopCommand, Field(discriminator="action")]
command_adapter = TypeAdapter(SpinalCommand)
