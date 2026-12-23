// include/basalt/vision/encoder_region.hpp - the room of the device region a request's pictures take, lent by the model.
#pragma once

#include <cstdint>
#include <functional>
#include <string>

namespace basalt::vision {

/// Where a region's room comes from: `room(bytes, err)` leaves at least `bytes` free on the card (false: it cannot, with
/// nothing lent); `give_back()` runs once the region is gone, after the last picture of a request.
struct RegionLender {
    std::function<bool(uint64_t, std::string&)> room;
    std::function<void()> give_back;
};

}  // namespace basalt::vision
