from typing import Optional, List
from storage.base import StorageBackend, SessionInfo


class SessionManager:
    def __init__(self, storage: StorageBackend):
        self.storage = storage
        self.current_session_id: Optional[str] = None

    def list_sessions(self) -> List[SessionInfo]:
        return self.storage.list_sessions()

    def create_session(self, character_id: int, character_name: str, name: Optional[str] = None) -> str:
        if name is None:
            name = f"与{character_name}的对话"
        session_id = self.storage.create_session(name, character_id)
        self.current_session_id = session_id
        return session_id

    def select_session(self, session_id: str) -> bool:
        info = self.storage.get_session_info(session_id)
        if info:
            self.current_session_id = session_id
            return True
        return False

    def has_current_session(self) -> bool:
        return self.current_session_id is not None

    def delete_session(self, session_id: str) -> bool:
        if self.current_session_id == session_id:
            self.current_session_id = None
        return self.storage.delete_session(session_id)

    def get_current_session_info(self) -> Optional[SessionInfo]:
        if self.current_session_id is None:
            return None
        return self.storage.get_session_info(self.current_session_id)

    def rename_session(self, session_id: str, name: str) -> bool:
        return self.storage.update_session_name(session_id, name)
