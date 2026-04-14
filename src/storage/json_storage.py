import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from storage.base import StorageBackend, Message, SessionInfo


class JSONStorage(StorageBackend):
    def __init__(self, data_dir: str = "data/sessions"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def _get_session_file(self, session_id: str) -> Path:
        return self.data_dir / f"{session_id}.json"

    def _generate_session_id(self) -> str:
        return f"sess_{uuid.uuid4().hex[:12]}"

    def list_sessions(self) -> List[SessionInfo]:
        sessions = []
        for file_path in self.data_dir.glob("sess_*.json"):
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                sessions.append(SessionInfo(
                    session_id=data["session_id"],
                    name=data.get("name", "未命名会话"),
                    character_name=data.get("character_name", "未知"),
                    created_at=data.get("created_at", ""),
                    updated_at=data.get("updated_at", ""),
                    message_count=len(data.get("messages", []))
                ))
            except (json.JSONDecodeError, KeyError):
                continue
        sessions.sort(key=lambda x: x.updated_at, reverse=True)
        return sessions

    def create_session(self, name: str, character_name: str) -> str:
        session_id = self._generate_session_id()
        now = datetime.now().isoformat()
        data = {
            "session_id": session_id,
            "name": name,
            "character_name": character_name,
            "created_at": now,
            "updated_at": now,
            "messages": []
        }
        with open(self._get_session_file(session_id), "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return session_id

    def get_session_info(self, session_id: str) -> Optional[SessionInfo]:
        file_path = self._get_session_file(session_id)
        if not file_path.exists():
            return None
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return SessionInfo(
                session_id=data["session_id"],
                name=data.get("name", "未命名会话"),
                character_name=data.get("character_name", "未知"),
                created_at=data.get("created_at", ""),
                updated_at=data.get("updated_at", ""),
                message_count=len(data.get("messages", []))
            )
        except (json.JSONDecodeError, KeyError):
            return None

    def delete_session(self, session_id: str) -> bool:
        file_path = self._get_session_file(session_id)
        if file_path.exists():
            file_path.unlink()
            return True
        return False

    def save_messages(self, session_id: str, messages: List[Message]) -> None:
        file_path = self._get_session_file(session_id)
        if not file_path.exists():
            raise FileNotFoundError(f"Session {session_id} not found")
        
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        data["messages"] = [
            {"role": m.role, "content": m.content, "timestamp": m.timestamp}
            for m in messages
        ]
        data["updated_at"] = datetime.now().isoformat()
        
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load_messages(self, session_id: str) -> List[Message]:
        file_path = self._get_session_file(session_id)
        if not file_path.exists():
            return []
        
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        return [
            Message(**msg) for msg in data.get("messages", [])
        ]

    def update_session_name(self, session_id: str, name: str) -> bool:
        file_path = self._get_session_file(session_id)
        if not file_path.exists():
            return False
        
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        data["name"] = name
        data["updated_at"] = datetime.now().isoformat()
        
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return True
