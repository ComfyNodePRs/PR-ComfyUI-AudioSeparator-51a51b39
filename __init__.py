from .audio_separator_node import AudioSeparatorNode

NODE_CLASS_MAPPINGS = {
    "AudioSeparatorNode": AudioSeparatorNode
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AudioSeparatorNode": "🎧 Audio Separator"
}

__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']