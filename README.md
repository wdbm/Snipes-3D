![](media/Snipes-3D_logo.gif)

# Snipes-3D

Snipes-3D is a first-person maze shooter using [yutu](https://pypi.org/project/yutu) for coloured Braille terminals or pixel graphics in Pygame and VisPy windows. Destroy the snipes and ghosts and generators to clear the maze.

Snipes-3D emulates ideas seen in the port of [Snipes](https://github.com/Davidebyzero/Snipes) by David Ellsworth, permission for which was granted by original authors Drew Major and Kyle Powell.

## Setup

```Bash
sudo apt install kitty
```

```Bash
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install snipes-3d
snipes-3d
```

Snipes-3D can be launched using explicit backends in ways like the following:

```Bash
snipes-3d --backend=pygame
snipes-3d --backend=vispy
kitty snipes-3d --backend=tty
```

There is also an autoplay demo mode:

```Bash
snipes-3d --demo
```

## References

Ideas of the [Lest](https://github.com/needlestack/lest-c64) game by Jonathan Field informed emulation of some elements of the game, while no Lest code was used. Snipes-3D uses the separate [yutu library](https://github.com/wdbm/yutu) for rendering and input and Snipes-3D, specifically any elements not original to the 1982 Snipes game, is distributed under [GPL-3.0-or-later](https://github.com/wdbm/Snipes-3D/blob/main/LICENSE).
