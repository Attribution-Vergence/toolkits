#!/usr/bin/env python3
"""
Model Layer Access Utilities

This module provides unified layer access for different model architectures.
The approach is to match layers by traversing model.named_modules() and matching
against patterns defined in config.

Design Principles:
1. Use model.named_modules() to find layers - no hardcoded paths
2. Match layers by name patterns (e.g., "layer.5", "resblocks.6")
3. Support capture types: "layer_output", "attention_output", "attn_map", "attn_value"
4. Auto-detect model structure from named_modules()

Date: 2026-02-27
"""

from typing import Optional, List, Dict, Any, Callable
import torch
import torch.nn as nn
import re


# =============================================================================
# Layer Finder
# =============================================================================

class LayerFinder:
    """
    Find layers in a model by matching names from config
    """

    def __init__(self, model: nn.Module):
        """
        Initialize finder

        Args:
            model: The model to search in
        """
        self.model = model
        # Build name to module mapping
        self._module_map: Dict[str, nn.Module] = {}
        for name, module in model.named_modules():
            if name:  # Skip empty names
                self._module_map[name] = module

    def find_layer(self, layer_pattern: str, capture_type: str = "layer_output") -> Optional[nn.Module]:
        """
        Find layer by pattern matching

        Args:
            layer_pattern: Layer name pattern (e.g., "encoder.layer.5", "resblocks.6")
            capture_type: Type of layer to find

        Returns:
            Layer module or None
        """
        # Direct match
        if layer_pattern in self._module_map:
            module = self._module_map[layer_pattern]
            return self._apply_capture_type(module, layer_pattern, capture_type)

        # Try partial matches - check if layer_pattern is a suffix
        partial_matches = []
        for name, module in self._module_map.items():
            # Check if pattern is a suffix of name
            if name.endswith(f".{layer_pattern}") or name == layer_pattern:
                partial_matches.append((name, module))

        if len(partial_matches) == 1:
            name, module = partial_matches[0]
            return self._apply_capture_type(module, name, capture_type)
        elif len(partial_matches) > 0:
            # Return the deepest match (longest name)
            partial_matches.sort(key=lambda x: len(x[0]), reverse=True)
            name, module = partial_matches[0]
            return self._apply_capture_type(module, name, capture_type)

        return None

    def _apply_capture_type(self, module: nn.Module, layer_name: str, capture_type: str) -> Optional[nn.Module]:
        """
        Apply capture type to get the right submodule

        Args:
            module: Base module
            layer_name: Full layer name
            capture_type: Type of layer to extract

        Returns:
            Module based on capture type
        """
        if capture_type == "layer_output":
            return module

        elif capture_type == "attention_output":
            # For transformer models, attention is usually a sub-module
            if hasattr(module, 'attention'):
                return module.attention
            # Try common patterns
            for attr in ['attn', 'self_attention', 'attn_block']:
                if hasattr(module, attr):
                    return getattr(module, attr)
            return module

        elif capture_type == "attn_map":
            # For attention map, we need the proxy
            if hasattr(module, 'attention') and hasattr(module.attention, 'attn_map_proxy'):
                return module.attention.attn_map_proxy
            # Try direct proxy access
            if hasattr(module, 'attn_map_proxy'):
                return module.attn_map_proxy
            return None

        elif capture_type == "attn_value":
            # For value matrix (before attention computation), we need the value_proxy
            if hasattr(module, 'attention') and hasattr(module.attention, 'value_proxy'):
                return module.attention.value_proxy
            # Try direct proxy access
            if hasattr(module, 'value_proxy'):
                return module.value_proxy
            return None

        elif capture_type == "attention_output_proxy":
            if hasattr(module, 'attention') and hasattr(module.attention, 'attention_output_proxy'):
                return module.attention.attention_output_proxy
            if hasattr(module, 'attention_output_proxy'):
                return module.attention_output_proxy
            return None

        return module

    def find_layers_by_pattern(self, pattern: str) -> List[nn.Module]:
        """
        Find all layers matching a pattern (regex)

        Args:
            pattern: Regex pattern (e.g., "layer\\.\\d+", "resblocks\\.\\d+")

        Returns:
            List of matching modules
        """
        regex = re.compile(pattern)
        matches = []
        for name, module in self._module_map.items():
            if regex.search(name):
                matches.append(module)
        return matches

    def print_structure(self, max_depth: int = 3, max_modules: int = 50):
        """
        Print model structure for debugging

        Args:
            max_depth: Maximum depth to print
            max_modules: Maximum number of modules to print
        """
        print(f"\nModel structure: {type(self.model).__name__}")
        print("=" * 60)

        count = 0
        for name, module in self.model.named_modules():
            if not name:
                continue

            depth = name.count('.')
            if depth > max_depth:
                continue

            # Print key modules
            if any(x in name for x in ['layer', 'block', 'resblock', 'encoder', 'transformer', 'attention']):
                indent = "  " * depth
                print(f"{indent}{name}: {type(module).__name__}")
                count += 1

                if count >= max_modules:
                    print(f"... (showing {max_modules} of {len(self._module_map)} modules)")
                    break


# =============================================================================
# Config Validator
# =============================================================================

def validate_layer_config(config: Dict[str, Any], model: nn.Module = None) -> Dict[str, Any]:
    """
    Validate layer configuration

    Args:
        config: Layer config dict
        model: Optional model to validate against

    Returns:
        Validation result dict with 'valid', 'errors', 'warnings' keys
    """
    result = {
        "valid": True,
        "errors": [],
        "warnings": [],
        "layers_found": [],
        "layers_not_found": []
    }

    # Check required fields
    if "target_layers" not in config:
        result["valid"] = False
        result["errors"].append("Missing 'target_layers' in config")
        return result

    target_layers = config.get("target_layers", [])

    if not target_layers:
        result["valid"] = False
        result["errors"].append("'target_layers' is empty")
        return result

    # Check attention_proxy config
    attention_proxy = config.get("attention_proxy", {})
    enable_proxy = attention_proxy.get("enabled", False)

    # Validate each layer
    finder = LayerFinder(model) if model else None

    for layer_cfg in target_layers:
        name = layer_cfg.get("name", "")
        layer_index = layer_cfg.get("layer_index")
        is_attn_map = layer_cfg.get("is_attn_map", False)
        capture_type = layer_cfg.get("capture_type", "layer_output")

        # Check required fields
        if not name and layer_index is None:
            result["valid"] = False
            result["errors"].append(f"Layer config missing both 'name' and 'layer_index': {layer_cfg}")
            continue

        # If model provided, try to find the layer
        if finder and name:
            layer = finder.find_layer(name, capture_type)
            if layer:
                result["layers_found"].append({
                    "name": name,
                    "type": type(layer).__name__,
                    "capture_type": capture_type
                })
            else:
                result["layers_not_found"].append(name)
                result["warnings"].append(f"Layer not found: {name}")

        # Check is_attn_map without attention_proxy enabled
        if is_attn_map and not enable_proxy:
            result["warnings"].append(
                f"Layer '{name}' has is_attn_map=true but attention_proxy.enabled=false"
            )

        # Check capture_type consistency
        if is_attn_map and capture_type != "attn_map":
            result["warnings"].append(
                f"Layer '{name}' has is_attn_map=true but capture_type='{capture_type}'"
            )

    return result


def print_config_validation(config: Dict[str, Any], model: nn.Module = None):
    """
    Print config validation result

    Args:
        config: Layer config
        model: Model to validate against
    """
    result = validate_layer_config(config, model)

    print("\n" + "=" * 60)
    print("Config Validation Result")
    print("=" * 60)

    print(f"\nValid: {result['valid']}")

    if result['errors']:
        print("\nErrors:")
        for err in result['errors']:
            print(f"  ✗ {err}")

    if result['warnings']:
        print("\nWarnings:")
        for warn in result['warnings']:
            print(f"  ⚠ {warn}")

    if result['layers_found']:
        print("\nLayers Found:")
        for layer in result['layers_found']:
            print(f"  ✓ {layer['name']}: {layer['type']} ({layer['capture_type']})")

    if result['layers_not_found']:
        print("\nLayers Not Found:")
        for name in result['layers_not_found']:
            print(f"  ✗ {name}")

    print("=" * 60)


# =============================================================================
# Main
# =============================================================================

