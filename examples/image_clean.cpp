// Image cleaning: load an image with stb, filter each colour channel in the
// 2D frequency domain, and save the result with stb.
//
// Usage:
//   image_clean <input> <output> <lowpass|highpass|bandpass|bandstop> <cutoff_low> [cutoff_high]
//               [--transition <width>]
//
// Cutoffs are radial frequencies in cycles per pixel, in [0, sqrt(0.5)] (about 0.707).
// --transition gives the width of a raised-cosine transition band around each cutoff,
// in the same unit; the default 0 is the brick-wall mask.
//
// Input: PNG, JPEG, BMP, TGA, GIF, PSD, PIC, PNM and HDR. Images with 16-bit samples
// are read at full precision; all samples are converted to floats in [0, 1].
// Output: the format follows the extension of <output>.
//   .png, .jpg/.jpeg, .bmp: 8-bit; values are clamped to [0, 1] and rounded to 256 levels.
//   .pfm: 32-bit float, exact and unclamped (1 or 3 channels).
//   .hdr: Radiance RGBE, which keeps an 8-bit mantissa per channel. Use .pfm for precision.
// Alpha channels (2- and 4-channel images) are copied unchanged.

#define STB_IMAGE_IMPLEMENTATION
#include "stb/stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb/stb_image_write.h"

#include <fft/fft.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void print_usage(const char* program) {
    std::fprintf(stderr,
                 "usage: %s <input> <output> <lowpass|highpass|bandpass|bandstop> "
                 "<cutoff_low> [cutoff_high] [--transition <width>]\n"
                 "  cutoffs in cycles per pixel, in [0, sqrt(0.5)]\n"
                 "  output: .png, .jpg, .jpeg, .bmp (8-bit), .pfm (float), .hdr (RGBE)\n",
                 program);
}

Spectrum::FilterType parse_type(const std::string& name) {
    if (name == "lowpass") return Spectrum::FilterType::LowPass;
    if (name == "highpass") return Spectrum::FilterType::HighPass;
    if (name == "bandpass") return Spectrum::FilterType::BandPass;
    if (name == "bandstop") return Spectrum::FilterType::BandStop;
    throw std::invalid_argument("unknown filter type: " + name);
}

bool ends_with(const std::string& text, const std::string& suffix) {
    return text.size() >= suffix.size() &&
           text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
}

/// Interleaved floating-point image. LDR inputs are scaled to [0, 1].
struct Image {
    int width = 0;
    int height = 0;
    int channels = 0;
    std::vector<float> pixels;
};

/**
 * @brief Loads an image at the precision of its file.
 *
 * stbi_loadf() reduces 16-bit PNG files to 8 bits, so 16-bit files are read with
 * stbi_load_16() and converted here. HDR files are already floats.
 */
Image load_image(const std::string& path) {
    Image img;
    const char* name = path.c_str();

    if (stbi_is_hdr(name)) {
        float* data = stbi_loadf(name, &img.width, &img.height, &img.channels, 0);
        if (data == nullptr)
            throw std::runtime_error("cannot load " + path + ": " + stbi_failure_reason());
        const auto count = static_cast<std::size_t>(img.width) * img.height * img.channels;
        img.pixels.assign(data, data + count);
        stbi_image_free(data);
        return img;
    }

    if (stbi_is_16_bit(name)) {
        stbi_us* data = stbi_load_16(name, &img.width, &img.height, &img.channels, 0);
        if (data == nullptr)
            throw std::runtime_error("cannot load " + path + ": " + stbi_failure_reason());
        const auto count = static_cast<std::size_t>(img.width) * img.height * img.channels;
        img.pixels.resize(count);
        for (std::size_t i = 0; i < count; ++i)
            img.pixels[i] = static_cast<float>(data[i]) / 65535.0f;
        stbi_image_free(data);
        return img;
    }

    unsigned char* data = stbi_load(name, &img.width, &img.height, &img.channels, 0);
    if (data == nullptr)
        throw std::runtime_error("cannot load " + path + ": " + stbi_failure_reason());
    const auto count = static_cast<std::size_t>(img.width) * img.height * img.channels;
    img.pixels.resize(count);
    for (std::size_t i = 0; i < count; ++i)
        img.pixels[i] = static_cast<float>(data[i]) / 255.0f;
    stbi_image_free(data);
    return img;
}

/// Writes @p img in the format chosen by the extension of @p path.
/**
 * @brief Writes a Portable Float Map: 32-bit floats, little-endian, unscaled, unclamped.
 *
 * stb has no float writer that keeps full precision: its .hdr output stores RGBE with an
 * 8-bit mantissa. PFM is uncompressed and exact. It holds one channel (Pf) or three (PF).
 */
bool save_pfm(const std::string& path, const Image& img) {
    if (img.channels != 1 && img.channels != 3)
        throw std::invalid_argument("PFM output needs 1 or 3 channels, image has " +
                                    std::to_string(img.channels));
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr)
        return false;

    std::fprintf(f, "%s\n%d %d\n-1.0\n", img.channels == 3 ? "PF" : "Pf", img.width, img.height);

    // PFM stores rows bottom to top.
    const auto w = static_cast<std::size_t>(img.width);
    const auto row_values = w * static_cast<std::size_t>(img.channels);
    std::vector<unsigned char> bytes(row_values * sizeof(float));
    bool ok = true;
    for (int y = img.height - 1; y >= 0 && ok; --y) {
        const float* row = img.pixels.data() + static_cast<std::size_t>(y) * row_values;
        for (std::size_t i = 0; i < row_values; ++i) {
            std::uint32_t bits = 0;
            std::memcpy(&bits, &row[i], sizeof bits);
            bytes[4 * i + 0] = static_cast<unsigned char>(bits & 0xFFu);
            bytes[4 * i + 1] = static_cast<unsigned char>((bits >> 8) & 0xFFu);
            bytes[4 * i + 2] = static_cast<unsigned char>((bits >> 16) & 0xFFu);
            bytes[4 * i + 3] = static_cast<unsigned char>((bits >> 24) & 0xFFu);
        }
        ok = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
    }
    return std::fclose(f) == 0 && ok;
}

bool save_image(const std::string& path, const Image& img) {
    if (ends_with(path, ".pfm"))
        return save_pfm(path, img);
    if (ends_with(path, ".hdr"))
        return stbi_write_hdr(path.c_str(), img.width, img.height, img.channels,
                              img.pixels.data()) != 0;

    std::vector<unsigned char> bytes(img.pixels.size());
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        const float v = std::clamp(img.pixels[i], 0.0f, 1.0f);
        bytes[i] = static_cast<unsigned char>(std::round(v * 255.0f));
    }

    const int w = img.width;
    const int h = img.height;
    const int c = img.channels;
    if (ends_with(path, ".png"))
        return stbi_write_png(path.c_str(), w, h, c, bytes.data(), w * c) != 0;
    if (ends_with(path, ".jpg") || ends_with(path, ".jpeg"))
        return stbi_write_jpg(path.c_str(), w, h, c, bytes.data(), 95) != 0;
    if (ends_with(path, ".bmp"))
        return stbi_write_bmp(path.c_str(), w, h, c, bytes.data()) != 0;
    throw std::invalid_argument("unsupported output extension: " + path);
}

} // namespace

int main(int argc, char** argv) {
    std::vector<std::string> positional;
    float transition = 0.0f;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--transition") {
                if (i + 1 >= argc) {
                    print_usage(argv[0]);
                    return 2;
                }
                transition = std::stof(argv[++i]);
            } else {
                positional.push_back(arg);
            }
        }
    } catch (const std::exception&) {
        print_usage(argv[0]);
        return 2;
    }

    if (positional.size() < 4 || positional.size() > 5) {
        print_usage(argv[0]);
        return 2;
    }

    const std::string& input = positional[0];
    const std::string& output = positional[1];

    try {
        const Spectrum::FilterType type = parse_type(positional[2]);
        const float cutoff_low = std::stof(positional[3]);
        const float cutoff_high = (positional.size() == 5) ? std::stof(positional[4]) : 0.0f;

        Image img = load_image(input);
        const auto rows = static_cast<std::size_t>(img.height);
        const auto cols = static_cast<std::size_t>(img.width);
        const auto stride = static_cast<std::size_t>(img.channels);

        // Two- and four-channel images carry alpha in the last channel: leave it alone.
        const int color_channels = (img.channels == 2 || img.channels == 4)
                                       ? img.channels - 1 : img.channels;

        std::vector<float> plane(rows * cols);
        for (int c = 0; c < color_channels; ++c) {
            const auto ch = static_cast<std::size_t>(c);
            for (std::size_t i = 0; i < plane.size(); ++i)
                plane[i] = img.pixels[i * stride + ch];

            const auto filtered = Spectrum::filter_real_2d(plane, rows, cols, type,
                                                           cutoff_low, cutoff_high, transition);

            for (std::size_t i = 0; i < filtered.size(); ++i)
                img.pixels[i * stride + ch] = filtered[i];
        }

        if (!save_image(output, img)) {
            std::fprintf(stderr, "cannot write %s\n", output.c_str());
            return 1;
        }
        std::printf("%s -> %s (%dx%d, %d channels, %s)\n", input.c_str(), output.c_str(),
                    img.width, img.height, img.channels, positional[2].c_str());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
