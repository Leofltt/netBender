#pragma once

#include <JuceHeader.h>
#include "IBendableParameters.h"
#include "bending/BendingManager.h"

#include <functional>
#include <string>
#include <vector>

/**
 * Right-hand WEIGHTS tab inspector for transformer (`dit.*` / `prompt.*`) delegate
 * weight bending in `NetBenderSampler`.
 */
class SamplerWeightBendPanel final : public juce::Component {
public:
    SamplerWeightBendPanel(IBendableParameters* params, BendingManager& bending_manager);

    std::function<void(bool show)> on_toggle_canvas;
    std::function<void(const std::string& layer_name)> on_layer_selected;
    std::function<void()> on_drag_peek_start;
    std::function<void()> on_drag_peek_end;
    std::function<void(const std::string& layer_name)> on_weight_changed;
    std::function<void()> on_canvas_repaint;

    auto refresh_layers() -> void;
    auto set_canvas_shown(bool shown) -> void;
    [[nodiscard]] auto get_selected_layer() const -> std::string;

    auto paint(juce::Graphics& g) -> void override;
    auto resized() -> void override;

private:
    enum class ScopeFilter { DiT = 0, Prompt, AE, All };

    auto rebuild_layer_combo() -> void;
    auto sync_sliders_from_layer() -> void;
    auto push_sliders_to_backend(bool notify_regen) -> void;

    IBendableParameters* m_params{nullptr};
    BendingManager& m_bending;
    std::vector<std::string> m_all_layers;
    std::vector<std::string> m_filtered_layers;
    ScopeFilter m_scope{ScopeFilter::DiT};
    bool m_canvas_shown{false};

    juce::TextButton m_toggle_canvas_btn{"SHOW WEIGHTS"};

    juce::TextButton m_scope_dit_btn{"DiT"};
    juce::TextButton m_scope_prompt_btn{"PROMPT"};
    juce::TextButton m_scope_ae_btn{"AE"};
    juce::TextButton m_scope_all_btn{"ALL"};

    juce::Label m_cat_label{"", "TYPE"};
    juce::ComboBox m_cat_combo;
    juce::Label m_layer_label{"", "LAYER"};
    juce::ComboBox m_layer_combo;

    juce::Label m_scale_label{"", "SCALE"};
    juce::Slider m_scale_slider;
    juce::Label m_offset_label{"", "OFFSET"};
    juce::Slider m_offset_slider;
    juce::Label m_heat_label{"", "HEAT"};
    juce::Slider m_heat_slider;
    juce::Label m_bridge_src_label{"", "BRIDGE"};
    juce::ComboBox m_bridge_src_combo;
    juce::Label m_bridge_depth_label{"", "DEPTH"};
    juce::Slider m_bridge_depth_slider;

    juce::TextButton m_invert_btn{"INVERT"};
    juce::TextButton m_scramble_btn{"SCRAMBLE"};
    juce::TextButton m_reset_layer_btn{"RESET LAYER"};
    juce::TextButton m_reset_all_btn{"RESET ALL"};
};
