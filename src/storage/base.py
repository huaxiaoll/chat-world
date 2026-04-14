from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional


@dataclass
class Message:
    role: str
    content: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    character_id: Optional[int] = None
    character_name: Optional[str] = None


@dataclass
class SessionInfo:
    session_id: str
    name: str
    character_name: str
    created_at: str
    updated_at: str
    message_count: int
    character_id: Optional[int] = None


@dataclass
class CharacterInfo:
    id: int
    name: str
    description: str
    personality: str
    background: str
    greeting: str
    is_default: bool


class StorageBackend(ABC):
    @abstractmethod
    def list_sessions(self) -> List[SessionInfo]:
        pass

    @abstractmethod
    def create_session(self, name: str, character_id: int) -> str:
        pass

    @abstractmethod
    def get_session_info(self, session_id: str) -> Optional[SessionInfo]:
        pass

    @abstractmethod
    def delete_session(self, session_id: str) -> bool:
        pass

    @abstractmethod
    def save_messages(self, session_id: str, messages: List[Message]) -> None:
        pass

    @abstractmethod
    def load_messages(self, session_id: str) -> List[Message]:
        pass

    @abstractmethod
    def update_session_name(self, session_id: str, name: str) -> bool:
        pass

    @abstractmethod
    def get_default_character(self) -> Optional[CharacterInfo]:
        pass

    @abstractmethod
    def get_character_by_id(self, character_id: int) -> Optional[CharacterInfo]:
        pass

    @abstractmethod
    def get_character_by_name(self, name: str) -> Optional[CharacterInfo]:
        pass

    @abstractmethod
    def create_character(
        self,
        name: str,
        description: str,
        personality: str,
        background: str,
        greeting: str,
        is_default: bool
    ) -> CharacterInfo:
        pass

    @abstractmethod
    def update_character(
        self,
        character_id: int,
        name: Optional[str] = None,
        description: Optional[str] = None,
        personality: Optional[str] = None,
        background: Optional[str] = None,
        greeting: Optional[str] = None,
        is_default: Optional[bool] = None
    ) -> CharacterInfo:
        pass

    @abstractmethod
    def list_characters(self) -> List[CharacterInfo]:
        pass
