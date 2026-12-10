// jsdom has no media playback: stub the calls the engine makes so tests stay quiet.
HTMLMediaElement.prototype.pause = function pause() {}
HTMLMediaElement.prototype.load = function load() {}
HTMLMediaElement.prototype.play = function play() {
  return Promise.resolve()
}
