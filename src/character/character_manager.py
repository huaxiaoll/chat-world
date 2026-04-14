from typing import Optional, List
from character.character import Character
from storage.base import CharacterInfo


class CharacterManager:
    def __init__(self, storage):
        self.storage = storage
        self._cache: dict[int, Character] = {}
    
    def get_default_character(self) -> Optional[Character]:
        info = self.storage.get_default_character()
        if info is None:
            return None
        return self._to_character(info)
    
    def get_character_by_id(self, character_id: int) -> Optional[Character]:
        if character_id in self._cache:
            return self._cache[character_id]
        
        info = self.storage.get_character_by_id(character_id)
        if info is None:
            return None
        
        character = self._to_character(info)
        self._cache[character_id] = character
        return character
    
    def get_character_by_name(self, name: str) -> Optional[Character]:
        info = self.storage.get_character_by_name(name)
        if info is None:
            return None
        return self._to_character(info)
    
    def list_characters(self) -> List[Character]:
        infos = self.storage.list_characters()
        return [self._to_character(info) for info in infos]
    
    def create_character(
        self,
        name: str,
        description: str = "",
        personality: str = "",
        background: str = "",
        greeting: str = "",
        is_default: bool = False
    ) -> Character:
        info = self.storage.create_character(
            name=name,
            description=description,
            personality=personality,
            background=background,
            greeting=greeting,
            is_default=is_default
        )
        character = self._to_character(info)
        self._cache[info.id] = character
        return character
    
    def update_character(
        self,
        character_id: int,
        name: Optional[str] = None,
        description: Optional[str] = None,
        personality: Optional[str] = None,
        background: Optional[str] = None,
        greeting: Optional[str] = None,
        is_default: Optional[bool] = None
    ) -> Character:
        info = self.storage.update_character(
            character_id=character_id,
            name=name,
            description=description,
            personality=personality,
            background=background,
            greeting=greeting,
            is_default=is_default
        )
        character = self._to_character(info)
        self._cache[character_id] = character
        return character
    
    def _to_character(self, info: CharacterInfo) -> Character:
        return Character(
            id=info.id,
            name=info.name,
            description=info.description,
            personality=info.personality,
            background=info.background,
            greeting=info.greeting
        )
