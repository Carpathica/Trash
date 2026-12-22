"""This module includes classes to define configurations."""

from typing import Any, Dict, Optional

from pyaml_env import parse_config


class LLMHeadersConfiguration:
    def __init__(self, config_data):
        self.content_type = str(config_data['content_type'])
        self.authorization = str(config_data['authorization'])
        
class RoiConfiguration:
    def __init__(self, config_data):
        self.base_url = str(config_data['base_url'])


class LLMConfiguration:
    def __init__(self, config_data):
        self.llm_host = str(config_data['llm_host'])
        self.llm_host_tokens = str(config_data['llm_host_tokens'])
        self.model = str(config_data['model'])
        self.headers = LLMHeadersConfiguration(config_data['headers'])
        self.temperature = float(config_data['temperature'])
        self.repetition_penalty = float(config_data['repetition_penalty'])
        self.presence_penalty = float(config_data['presence_penalty'])
        self.max_tokens = int(config_data['max_tokens'])
        self.top_p = float(config_data['top_p'])
        self.min_p = float(config_data['min_p'])
        self.seed = int(config_data['seed'])


class CommonConfiguration:
    def __init__(self, config_data):
        self.log_file_path = str(config_data['log_file_path'])
        self.db_connection_string = str(config_data['db_connection_string'])
        self.log_level = str(config_data['log_level'])
        self.cors_origins = ["*"]
        if isinstance(config_data.get('cors_origins'), str):
            self.cors_origins = str(config_data['cors_origins']).split(',')
        self.allow_credentials = bool(int(config_data['allow_credentials'])) if isinstance(config_data.get('allow_credentials'), int) else False


class AuthConfiguration:
    def __init__(self, config_data):
        self.jwt_secret_key = str(config_data['jwt_secret_key'])
        self.jwt_algorithm = str(config_data['jwt_algorithm'])
        self.access_token_lifetime_minutes = int(config_data['access_token_lifetime_minutes'])
        self.refresh_token_lifetime_days = int(config_data['refresh_token_lifetime_days'])

class MinioConfiguration:
    def __init__(self, config_data):
        self.endpoint = str(config_data["endpoint"])
        self.access_key = str(config_data["access_key"])
        self.secret_key = str(config_data["secret_key"])
        self.bucket = str(config_data.get("bucket", "input-files"))
        self.document_bucket = str(config_data.get("document_bucket", "digital-archive"))
        self.document_prefix = str(
            config_data.get("document_prefix", "documents/pdf-recognition")
        ).strip("/")
        self.secure = str(config_data.get("secure", "false")).lower() in ("1", "true", "yes")

class Configuration:
    """Encapsulates all configuration parameters."""

    def __init__(self, config_file_path: Optional[str] = None):
        """Creates an instance of the class.

        There is 1 possibility to load configuration data:
            - from configuration file using a path;
        If attribute is not None, the configuration file is used.

        Args:
            config_file_path: A path to config file to load configuration data from.
        """
        if config_file_path is not None:
            self._load_from_config(config_file_path)
        else:
            raise ValueError('At least one of config_path must be not None.')

    def _load_data(self, data: Dict[str, Any]):
        """Loads configuration data from dictionary.

        Args:
            data: A configuration dictionary to load configuration data from.
        """
        self.common_config = CommonConfiguration(data['common'])
        self.auth = AuthConfiguration(data['auth'])
        self.llm_config = LLMConfiguration(data['llm'])
        self.roi = RoiConfiguration(data['roi'])
        self.minio = MinioConfiguration(data['minio'])

    def _load_from_config(self, config_file_path: str):
        """Reads configuration file and form configuration dictionary.

        Args:
            config_file_path: A configuration dictionary to load configuration data from.
        """
        data = parse_config(config_file_path)
        self._load_data(data)
