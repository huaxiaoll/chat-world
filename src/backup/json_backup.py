import json
from datetime import datetime
from pathlib import Path
from typing import List, Optional
from storage.base import Message, SessionInfo


class JSONBackup:
    def __init__(self, backup_dir: str = "data/backups"):
        self.backup_dir = Path(backup_dir)
        self.backup_dir.mkdir(parents=True, exist_ok=True)
    
    def backup_session(
        self,
        session_info: SessionInfo,
        messages: List[Message],
        character_name: str
    ) -> str:
        session_dir = self.backup_dir / session_info.session_id
        session_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        filename = f"{timestamp}.json"
        filepath = session_dir / filename
        
        backup_data = {
            "session_id": session_info.session_id,
            "name": session_info.name,
            "character_id": session_info.character_id,
            "character_name": character_name,
            "backup_time": datetime.now().isoformat(),
            "message_count": len(messages),
            "messages": [
                {
                    "role": m.role,
                    "character_id": m.character_id,
                    "character_name": m.character_name,
                    "content": m.content,
                    "timestamp": m.timestamp
                }
                for m in messages
            ]
        }
        
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(backup_data, f, ensure_ascii=False, indent=2)
        
        return str(filepath)
    
    def list_backups(self, session_id: str) -> List[dict]:
        session_dir = self.backup_dir / session_id
        if not session_dir.exists():
            return []
        
        backups = []
        for filepath in session_dir.glob("*.json"):
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                backups.append({
                    "filename": filepath.name,
                    "backup_time": data.get("backup_time", ""),
                    "message_count": data.get("message_count", 0)
                })
            except (json.JSONDecodeError, IOError):
                continue
        
        backups.sort(key=lambda x: x["backup_time"], reverse=True)
        return backups
    
    def get_latest_backup(self, session_id: str) -> Optional[dict]:
        backups = self.list_backups(session_id)
        if not backups:
            return None
        return backups[0]
